"""
Unit tests for agents/planner_agent.py

Uses AsyncMock for the Anthropic client so no live API calls are made.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.document_agent import AgentError
from agents.planner_agent import PlannerAgent
from agents.task_agent import Task, TaskStatus
from guardrails.models import DailyPlanOutput, WorkingMode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task(
    description: str,
    status: TaskStatus = TaskStatus.PENDING,
    task_id: str = "task-1",
) -> Task:
    return Task(
        id=task_id,
        description=description,
        status=status,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


def _make_valid_response_text() -> str:
    return json.dumps(
        {
            "tasks": ["Finish the report", "Review pull requests"],
            "reminders": ["Stand-up at 10am"],
            "tips": ["Take regular breaks to stay focused"],
        }
    )


def _make_mock_client(response_text: str) -> MagicMock:
    """Return a mock AsyncAnthropic client whose messages.create returns response_text."""
    mock_content = MagicMock()
    mock_content.text = response_text

    mock_response = MagicMock()
    mock_response.content = [mock_content]

    mock_messages = MagicMock()
    mock_messages.create = AsyncMock(return_value=mock_response)

    mock_client = MagicMock()
    mock_client.messages = mock_messages

    return mock_client


# ---------------------------------------------------------------------------
# 7.3 — Valid response returns DailyPlanOutput
# ---------------------------------------------------------------------------


class TestValidResponse:
    @pytest.mark.asyncio
    async def test_valid_json_returns_daily_plan_output(self) -> None:
        client = _make_mock_client(_make_valid_response_text())
        agent = PlannerAgent(client=client)
        tasks = [_make_task("Finish the report")]

        result = await agent.generate_plan(WorkingMode.PLAN, tasks)

        assert isinstance(result, DailyPlanOutput)
        assert len(result.tasks) >= 1
        assert len(result.reminders) >= 1
        assert len(result.tips) >= 1

    @pytest.mark.asyncio
    async def test_valid_response_contains_expected_tasks(self) -> None:
        client = _make_mock_client(_make_valid_response_text())
        agent = PlannerAgent(client=client)

        result = await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert isinstance(result, DailyPlanOutput)
        assert "Finish the report" in result.tasks

    @pytest.mark.asyncio
    async def test_claude_api_called_once_on_success(self) -> None:
        client = _make_mock_client(_make_valid_response_text())
        agent = PlannerAgent(client=client)

        await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert client.messages.create.call_count == 1


# ---------------------------------------------------------------------------
# 7.4 — Retry logic: invalid response triggers 3 total Claude API calls
# ---------------------------------------------------------------------------


class TestRetryLogic:
    @pytest.mark.asyncio
    async def test_invalid_json_triggers_three_attempts(self) -> None:
        """When Claude always returns invalid JSON, the agent retries 3 times total."""
        client = _make_mock_client("this is not valid json at all")
        agent = PlannerAgent(client=client)

        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert client.messages.create.call_count == 3
        assert isinstance(result, AgentError)

    @pytest.mark.asyncio
    async def test_invalid_schema_triggers_three_attempts(self) -> None:
        """When Claude returns JSON that fails DailyPlanOutput validation (empty lists),
        the agent retries 3 times total."""
        bad_json = json.dumps({"tasks": [], "reminders": [], "tips": []})
        client = _make_mock_client(bad_json)
        agent = PlannerAgent(client=client)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert client.messages.create.call_count == 3
        assert isinstance(result, AgentError)

    @pytest.mark.asyncio
    async def test_retry_uses_exponential_backoff(self) -> None:
        """Retries sleep for 1s then 2s."""
        client = _make_mock_client("bad json")
        agent = PlannerAgent(client=client)

        sleep_calls: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        with patch("asyncio.sleep", side_effect=fake_sleep):
            await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert sleep_calls == [1, 2]

    @pytest.mark.asyncio
    async def test_returns_agent_error_after_exhaustion(self) -> None:
        client = _make_mock_client("not json")
        agent = PlannerAgent(client=client)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert isinstance(result, AgentError)
        assert result.error_type == "OutputValidationError"
        assert result.component == "Planner_Agent"

    @pytest.mark.asyncio
    async def test_succeeds_on_second_attempt(self) -> None:
        """If the first call fails but the second succeeds, only 2 API calls are made."""
        bad_content = MagicMock()
        bad_content.text = "not json"

        good_content = MagicMock()
        good_content.text = _make_valid_response_text()

        bad_response = MagicMock()
        bad_response.content = [bad_content]

        good_response = MagicMock()
        good_response.content = [good_content]

        mock_messages = MagicMock()
        mock_messages.create = AsyncMock(side_effect=[bad_response, good_response])

        mock_client = MagicMock()
        mock_client.messages = mock_messages

        agent = PlannerAgent(client=mock_client)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await agent.generate_plan(WorkingMode.PLAN, [_make_task("Task A")])

        assert mock_client.messages.create.call_count == 2
        assert isinstance(result, DailyPlanOutput)


# ---------------------------------------------------------------------------
# 7.2 — Focus mode prompt
# ---------------------------------------------------------------------------


class TestFocusModePrompt:
    def test_focus_mode_prompt_contains_focus_instruction(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task(f"Task {i}", task_id=f"t{i}") for i in range(5)]

        prompt = agent._build_prompt(WorkingMode.FOCUS, tasks)

        assert "focus" in prompt.lower() or "Focus" in prompt

    def test_focus_mode_limits_to_three_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task(f"Task {i}", task_id=f"t{i}") for i in range(5)]

        prompt = agent._build_prompt(WorkingMode.FOCUS, tasks)

        # Only the first 3 task descriptions should appear
        assert "Task 0" in prompt
        assert "Task 1" in prompt
        assert "Task 2" in prompt
        assert "Task 3" not in prompt
        assert "Task 4" not in prompt

    def test_focus_mode_with_fewer_than_three_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task("Only task", task_id="t1")]

        prompt = agent._build_prompt(WorkingMode.FOCUS, tasks)

        assert "Only task" in prompt

    def test_focus_mode_prompt_mentions_highest_priority(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task("Task A", task_id="t1")]

        prompt = agent._build_prompt(WorkingMode.FOCUS, tasks)

        # Should mention limiting to top 3 / highest-priority
        lower = prompt.lower()
        assert "3" in prompt or "three" in lower or "highest" in lower or "focus" in lower

    @pytest.mark.asyncio
    async def test_focus_mode_prompt_sent_to_claude(self) -> None:
        """The prompt passed to Claude in focus mode should contain focus instructions."""
        client = _make_mock_client(_make_valid_response_text())
        agent = PlannerAgent(client=client)
        tasks = [_make_task(f"Task {i}", task_id=f"t{i}") for i in range(5)]

        await agent.generate_plan(WorkingMode.FOCUS, tasks)

        call_args = client.messages.create.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0] if call_args.args else []
        if not messages:
            messages = call_args.kwargs.get("messages", [])
        user_content = messages[0]["content"]
        assert "Task 3" not in user_content
        assert "Task 4" not in user_content


# ---------------------------------------------------------------------------
# 7.2 — Review mode prompt
# ---------------------------------------------------------------------------


class TestReviewModePrompt:
    def test_review_mode_prompt_contains_review_instruction(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Done task", status=TaskStatus.DONE, task_id="t1"),
            _make_task("Pending task", status=TaskStatus.PENDING, task_id="t2"),
        ]

        prompt = agent._build_prompt(WorkingMode.REVIEW, tasks)

        lower = prompt.lower()
        assert "review" in lower

    def test_review_mode_prompt_includes_completed_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Completed work item", status=TaskStatus.DONE, task_id="t1"),
            _make_task("Still pending", status=TaskStatus.PENDING, task_id="t2"),
        ]

        prompt = agent._build_prompt(WorkingMode.REVIEW, tasks)

        assert "Completed work item" in prompt

    def test_review_mode_prompt_includes_pending_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Done task", status=TaskStatus.DONE, task_id="t1"),
            _make_task("Remaining task", status=TaskStatus.PENDING, task_id="t2"),
        ]

        prompt = agent._build_prompt(WorkingMode.REVIEW, tasks)

        assert "Remaining task" in prompt

    def test_review_mode_no_completed_tasks_shows_placeholder(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task("Pending only", task_id="t1")]

        prompt = agent._build_prompt(WorkingMode.REVIEW, tasks)

        lower = prompt.lower()
        assert "no completed" in lower or "none" in lower or "yet" in lower

    def test_review_mode_includes_completed_summary_section(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Task done", status=TaskStatus.DONE, task_id="t1"),
        ]

        prompt = agent._build_prompt(WorkingMode.REVIEW, tasks)

        lower = prompt.lower()
        assert "completed" in lower


# ---------------------------------------------------------------------------
# 7.2 — Plan mode prompt
# ---------------------------------------------------------------------------


class TestPlanModePrompt:
    def test_plan_mode_prompt_contains_plan_instruction(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task("Task A", task_id="t1"), _make_task("Task B", task_id="t2")]

        prompt = agent._build_prompt(WorkingMode.PLAN, tasks)

        lower = prompt.lower()
        assert "plan" in lower

    def test_plan_mode_includes_all_pending_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Alpha task", task_id="t1"),
            _make_task("Beta task", task_id="t2"),
            _make_task("Gamma task", task_id="t3"),
            _make_task("Delta task", task_id="t4"),
            _make_task("Epsilon task", task_id="t5"),
        ]

        prompt = agent._build_prompt(WorkingMode.PLAN, tasks)

        for task in tasks:
            assert task.description in prompt

    def test_plan_mode_excludes_done_tasks(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [
            _make_task("Pending task", status=TaskStatus.PENDING, task_id="t1"),
            _make_task("Done task", status=TaskStatus.DONE, task_id="t2"),
        ]

        prompt = agent._build_prompt(WorkingMode.PLAN, tasks)

        assert "Pending task" in prompt
        assert "Done task" not in prompt

    def test_plan_mode_mentions_priority_grouping(self) -> None:
        agent = PlannerAgent(client=MagicMock())
        tasks = [_make_task("Task A", task_id="t1")]

        prompt = agent._build_prompt(WorkingMode.PLAN, tasks)

        lower = prompt.lower()
        assert "priority" in lower or "plan" in lower

    def test_plan_mode_with_empty_task_list(self) -> None:
        agent = PlannerAgent(client=MagicMock())

        prompt = agent._build_prompt(WorkingMode.PLAN, [])

        # Should not raise; prompt should still be generated
        assert isinstance(prompt, str)
        assert len(prompt) > 0
