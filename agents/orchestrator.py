"""
Orchestrator — central coordinator for the productivity-mcp system.

Holds references to all five sub-agents and exposes high-level workflow
methods that compose their capabilities:

- ingest_document: parse → insert tasks → embed → log document record
- get_daily_plan: fetch pending tasks → generate plan → log interaction
- search_tasks: semantic search → log interaction → return results
- send_reminder: fetch task → format message → deliver → log interaction
- log_interaction: persist an InteractionRecord → return acknowledgement

All public methods are instrumented with the @observe decorator for
structured logging and OpenTelemetry span creation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Union

from agents.delivery_agent import DeliveryAgent, DeliveryResult
from agents.document_agent import AgentError, DocumentAgent
from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.task_agent import InteractionRecord, TaskAgent, TaskStatus
from guardrails.models import DailyPlanOutput, WorkingMode
from observability.logger import observe

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

IngestResult = dict[str, Any]
SearchResult = dict[str, Any]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Central coordinator that delegates work to specialized sub-agents.

    Parameters
    ----------
    doc_agent:
        A ``DocumentAgent`` instance for file parsing.
    task_agent:
        A ``TaskAgent`` instance for SQLite CRUD operations.
    retrieval_agent:
        A ``RetrievalAgent`` instance for ChromaDB vector operations.
    planner_agent:
        A ``PlannerAgent`` instance for Claude-powered plan generation.
    delivery_agent:
        A ``DeliveryAgent`` instance for Telegram message delivery.
    """

    def __init__(
        self,
        doc_agent: DocumentAgent,
        task_agent: TaskAgent,
        retrieval_agent: RetrievalAgent,
        planner_agent: PlannerAgent,
        delivery_agent: DeliveryAgent,
    ) -> None:
        self._doc_agent = doc_agent
        self._task_agent = task_agent
        self._retrieval_agent = retrieval_agent
        self._planner_agent = planner_agent
        self._delivery_agent = delivery_agent

    # ------------------------------------------------------------------
    # Public workflow methods
    # ------------------------------------------------------------------

    @observe
    async def ingest_document(self, file_path: str, file_type: str) -> IngestResult:
        """Parse a document, insert each line as a task, embed it, and log the record.

        Parameters
        ----------
        file_path:
            Path to the document to ingest.
        file_type:
            File extension (e.g. ``.txt``, ``.pdf``).

        Returns
        -------
        dict
            ``{"task_count": N, "file_path": file_path}`` on success.
        AgentError
            If the document could not be parsed.
        """
        # 1. Parse the document
        parse_result = self._doc_agent.parse(file_path, file_type)

        # Propagate parse errors immediately
        if isinstance(parse_result, AgentError):
            return parse_result  # type: ignore[return-value]

        text: str = parse_result

        # 2. Split text into lines and insert each non-empty line as a task
        task_count = 0
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            task = self._task_agent.insert_task(stripped)
            # 3. Embed and upsert each new task into ChromaDB
            self._retrieval_agent.embed_and_upsert(task.id, task.description)
            task_count += 1

        return {"task_count": task_count, "file_path": file_path}

    @observe
    async def get_daily_plan(self, mode: WorkingMode) -> Union[DailyPlanOutput, AgentError]:
        """Retrieve pending tasks, generate a plan via Claude, and log the interaction.

        Parameters
        ----------
        mode:
            The working mode (focus / plan / review).

        Returns
        -------
        DailyPlanOutput
            On success.
        AgentError
            If the planner fails after all retries.
        """
        # 1. Retrieve all pending tasks
        tasks = self._task_agent.get_tasks(status=TaskStatus.PENDING)

        # 2. Generate the plan via Claude
        plan_result = await self._planner_agent.generate_plan(mode, tasks)

        # 3. Log the interaction regardless of success/failure
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name="get_daily_plan",
            input_summary=f"mode={mode.value}, task_count={len(tasks)}",
            outcome="success" if isinstance(plan_result, DailyPlanOutput) else "failure",
            created_at=_utc_now(),
        )
        self._task_agent.log_interaction(record)

        return plan_result

    @observe
    async def search_tasks(self, query: str, top_k: int = 5) -> SearchResult:
        """Perform a semantic search and log the interaction.

        Parameters
        ----------
        query:
            Natural-language search string.
        top_k:
            Maximum number of results to return.

        Returns
        -------
        dict
            ``{"results": [{"task_id": ..., "description": ..., "score": ...}]}``
        """
        # 1. Semantic search via RetrievalAgent
        hits = self._retrieval_agent.search(query, top_k=top_k)

        # 2. Log the interaction
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name="search_tasks",
            input_summary=f"query={query[:200]}, top_k={top_k}",
            outcome="success",
            created_at=_utc_now(),
        )
        self._task_agent.log_interaction(record)

        # 3. Build and return the result dict
        return {
            "results": [
                {
                    "task_id": hit.task.id,
                    "description": hit.task.description,
                    "score": hit.score,
                }
                for hit in hits
            ]
        }

    @observe
    async def send_reminder(
        self, task_id: str, message: str
    ) -> Union[DeliveryResult, AgentError]:
        """Retrieve a task, format a reminder, deliver it via Telegram, and log.

        Parameters
        ----------
        task_id:
            UUID of the task to remind about.
        message:
            Additional message text to include in the reminder.

        Returns
        -------
        DeliveryResult
            On successful delivery.
        AgentError
            If the task is not found or delivery fails.
        """
        # 1. Retrieve the task to confirm it exists
        tasks = self._task_agent.get_tasks()
        task = next((t for t in tasks if t.id == task_id), None)

        if task is None:
            error = AgentError(
                error_type="TaskNotFoundError",
                component="Orchestrator",
                message=f"Task not found: {task_id!r}",
                detail={"task_id": task_id},
                timestamp=_utc_now_iso(),
            )
            record = InteractionRecord(
                id=str(uuid.uuid4()),
                tool_name="send_reminder",
                input_summary=f"task_id={task_id}",
                outcome="failure",
                created_at=_utc_now(),
            )
            self._task_agent.log_interaction(record)
            return error  # type: ignore[return-value]

        # 2. Format the reminder message
        formatted = f"*Reminder*\n\nTask: {task.description}\n\n{message}"

        # 3. Deliver via DeliveryAgent (uses a placeholder chat_id from config)
        # The chat_id is passed as a parameter; for the orchestrator we use a
        # default that callers can override by passing it in message or via config.
        # Per the design, send_reminder takes task_id and message; the chat_id
        # comes from the delivery agent's context. We use a sentinel here and
        # let callers supply it via the message field if needed.
        # For the MCP server layer, the TELEGRAM_CHAT_ID config value is used.
        # We expose a separate parameter via a keyword argument for testability.
        delivery_result = await self._delivery_agent.send_message(
            text=formatted,
            chat_id=getattr(self, "_chat_id", "default"),
        )

        # 4. Log the interaction
        outcome = "success" if isinstance(delivery_result, DeliveryResult) else "failure"
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name="send_reminder",
            input_summary=f"task_id={task_id}, message={message[:100]}",
            outcome=outcome,
            created_at=_utc_now(),
        )
        self._task_agent.log_interaction(record)

        return delivery_result

    @observe
    def log_interaction(self, user_id: str, action: str) -> dict[str, str]:
        """Persist an InteractionRecord and return an acknowledgement.

        Parameters
        ----------
        user_id:
            Identifier of the user performing the action (stored as tool_name).
        action:
            Description of the action (stored as input_summary).

        Returns
        -------
        dict
            ``{"status": "logged"}``
        """
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name=user_id,
            input_summary=action,
            outcome="success",
            created_at=_utc_now(),
        )
        self._task_agent.log_interaction(record)
        return {"status": "logged"}
