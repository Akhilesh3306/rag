"""
Planner Agent — generates daily plans via the Claude API.

Calls claude-sonnet-4-20250514 with a mode-specific prompt, validates the
response against DailyPlanOutput, and retries up to 2 additional times on
OutputValidationError before returning a structured AgentError.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Union

import anthropic

from agents.document_agent import AgentError
from agents.task_agent import InteractionRecord, Task, TaskStatus
from guardrails.models import DailyPlanOutput, OutputValidationError, WorkingMode

if TYPE_CHECKING:
    from agents.task_agent import TaskAgent

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

PlanResult = Union[DailyPlanOutput, AgentError]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODEL = "claude-sonnet-4-20250514"
_MAX_ATTEMPTS = 3
_RETRY_DELAYS = [1, 2]  # seconds between attempt 1→2 and 2→3

_SYSTEM_PROMPT = (
    "You are a productivity assistant. "
    "Respond ONLY with valid JSON matching this schema exactly:\n"
    '{"tasks": ["<string>", ...], "reminders": ["<string>", ...], "tips": ["<string>", ...]}\n'
    "Each list must contain at least one item. Do not include any text outside the JSON object."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------


class PlannerAgent:
    """Generates daily plans by calling the Claude API and validating output.

    Parameters
    ----------
    client:
        An ``anthropic.AsyncAnthropic`` instance.  Injected for testability.
    task_agent:
        An optional ``TaskAgent`` instance.  When provided, an
        ``InteractionRecord`` is inserted after each ``generate_plan`` call.
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        task_agent: "TaskAgent | None" = None,
    ) -> None:
        self._client = client
        self._task_agent = task_agent

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def generate_plan(
        self, mode: WorkingMode, tasks: list[Task]
    ) -> PlanResult:
        """Generate a daily plan for the given working mode and task list.

        Calls the Claude API up to 3 times total (1 initial + 2 retries) on
        ``OutputValidationError``.  Returns a structured ``AgentError`` after
        exhausting all attempts.

        Parameters
        ----------
        mode:
            The working mode (focus / plan / review).
        tasks:
            The list of tasks to include in the plan.

        Returns
        -------
        DailyPlanOutput
            On success.
        AgentError
            After 3 failed validation attempts.
        """
        prompt = self._build_prompt(mode, tasks)
        last_error: OutputValidationError | None = None

        for attempt in range(_MAX_ATTEMPTS):
            if attempt > 0:
                delay = _RETRY_DELAYS[attempt - 1]
                await asyncio.sleep(delay)

            try:
                response = await self._client.messages.create(
                    model=_MODEL,
                    max_tokens=1024,
                    system=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_text = response.content[0].text
                parsed = json.loads(raw_text)
                plan = DailyPlanOutput(**parsed)

                # Log interaction on success if task_agent is available
                if self._task_agent is not None:
                    input_summary = f"mode={mode.value}, task_count={len(tasks)}"
                    record = InteractionRecord(
                        id=str(uuid.uuid4()),
                        tool_name="generate_plan",
                        input_summary=input_summary[:500],
                        outcome="success",
                        created_at=datetime.now(timezone.utc),
                    )
                    self._task_agent.log_interaction(record)

                return plan

            except Exception as exc:  # noqa: BLE001
                # Treat any parse / validation failure as an OutputValidationError
                last_error = OutputValidationError(
                    schema_field="DailyPlanOutput",
                    received_value=str(exc),
                )
                continue

        # All attempts exhausted
        plan_result: PlanResult = AgentError(
            error_type="OutputValidationError",
            component="Planner_Agent",
            message=(
                f"Claude API returned invalid output after {_MAX_ATTEMPTS} attempts."
            ),
            detail={
                "schema_field": last_error.schema_field if last_error else "unknown",
                "received_value": str(last_error.received_value) if last_error else "",
            },
            timestamp=_utc_now_iso(),
        )

        # Log interaction if task_agent is available
        if self._task_agent is not None:
            input_summary = f"mode={mode.value}, task_count={len(tasks)}"
            record = InteractionRecord(
                id=str(uuid.uuid4()),
                tool_name="generate_plan",
                input_summary=input_summary[:500],
                outcome="failure",
                created_at=datetime.now(timezone.utc),
            )
            self._task_agent.log_interaction(record)

        return plan_result

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(self, mode: WorkingMode, tasks: list[Task]) -> str:
        """Construct a Claude prompt tailored to the working mode.

        Parameters
        ----------
        mode:
            ``focus`` — limit to 3 highest-priority (first) tasks.
            ``review`` — include completed tasks summary.
            ``plan``   — include all pending tasks grouped by priority.
        tasks:
            Full task list; filtering is applied inside this method.

        Returns
        -------
        str
            The user-turn prompt to send to Claude.
        """
        if mode == WorkingMode.FOCUS:
            selected = tasks[:3]
            task_lines = "\n".join(
                f"- [{t.status.value}] {t.description}" for t in selected
            )
            instruction = (
                "Focus mode: concentrate ONLY on the 3 highest-priority tasks listed "
                "below. Do not include any other tasks in the plan."
            )
            return (
                f"{instruction}\n\n"
                f"Top 3 tasks:\n{task_lines}\n\n"
                "Generate a focused daily plan for these tasks."
            )

        elif mode == WorkingMode.REVIEW:
            completed = [t for t in tasks if t.status == TaskStatus.DONE]
            pending = [t for t in tasks if t.status != TaskStatus.DONE]

            completed_lines = (
                "\n".join(f"- {t.description}" for t in completed)
                if completed
                else "No completed tasks yet."
            )
            pending_lines = (
                "\n".join(f"- {t.description}" for t in pending)
                if pending
                else "No pending tasks."
            )
            instruction = (
                "Review mode: review the completed work and plan the remaining tasks."
            )
            return (
                f"{instruction}\n\n"
                f"Completed tasks:\n{completed_lines}\n\n"
                f"Pending tasks:\n{pending_lines}\n\n"
                "Generate a review-oriented daily plan that summarises completed work "
                "and outlines next steps."
            )

        else:  # WorkingMode.PLAN
            pending = [t for t in tasks if t.status != TaskStatus.DONE]
            task_lines = "\n".join(
                f"- [{t.status.value}] {t.description}" for t in pending
            )
            instruction = (
                "Plan mode: create a full daily plan covering ALL pending tasks, "
                "grouped by priority."
            )
            return (
                f"{instruction}\n\n"
                f"All pending tasks:\n{task_lines}\n\n"
                "Generate a comprehensive daily plan for all the tasks above."
            )
