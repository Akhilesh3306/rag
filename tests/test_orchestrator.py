"""
Integration tests for agents/orchestrator.py

Uses:
- In-memory SQLite (":memory:") for TaskAgent
- chromadb.EphemeralClient() for RetrievalAgent
- AsyncMock for the Anthropic client (PlannerAgent)
- AsyncMock for telegram.Bot (DeliveryAgent)

Tests cover the full ingest_document and get_daily_plan workflows.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import chromadb
import pytest

from agents.delivery_agent import DeliveryAgent
from agents.document_agent import DocumentAgent
from agents.orchestrator import Orchestrator
from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.task_agent import TaskAgent, TaskStatus
from guardrails.models import DailyPlanOutput, WorkingMode

# ---------------------------------------------------------------------------
# Schema path
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    """In-memory SQLite connection with the full schema applied."""
    conn = sqlite3.connect(":memory:")
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.commit()
    return conn


@pytest.fixture()
def task_agent(db_conn: sqlite3.Connection) -> TaskAgent:
    """TaskAgent backed by the in-memory connection."""
    return TaskAgent(db_path=":memory:", conn=db_conn)


@pytest.fixture()
def chroma_client() -> chromadb.ClientAPI:
    """Ephemeral (in-memory) ChromaDB client — no disk I/O."""
    return chromadb.EphemeralClient()


@pytest.fixture()
def retrieval_agent(chroma_client: chromadb.ClientAPI) -> RetrievalAgent:
    """RetrievalAgent using the ephemeral ChromaDB client."""
    # Use a unique collection name per test to avoid cross-test pollution
    collection_name = f"tasks_{uuid.uuid4().hex[:8]}"
    return RetrievalAgent(client=chroma_client, collection_name=collection_name)


@pytest.fixture()
def mock_anthropic_client() -> MagicMock:
    """Mock AsyncAnthropic client that returns a valid DailyPlanOutput JSON."""
    valid_response = json.dumps(
        {
            "tasks": ["Review pull requests", "Write unit tests"],
            "reminders": ["Stand-up at 10am"],
            "tips": ["Take regular breaks"],
        }
    )
    mock_content = MagicMock()
    mock_content.text = valid_response

    mock_response = MagicMock()
    mock_response.content = [mock_content]

    mock_messages = MagicMock()
    mock_messages.create = AsyncMock(return_value=mock_response)

    mock_client = MagicMock()
    mock_client.messages = mock_messages
    return mock_client


@pytest.fixture()
def planner_agent(mock_anthropic_client: MagicMock) -> PlannerAgent:
    """PlannerAgent using the mocked Anthropic client."""
    return PlannerAgent(client=mock_anthropic_client)


@pytest.fixture()
def mock_telegram_bot() -> MagicMock:
    """Mock telegram.Bot whose send_message is an AsyncMock."""
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock())
    return bot


@pytest.fixture()
def delivery_agent(mock_telegram_bot: MagicMock) -> DeliveryAgent:
    """DeliveryAgent using the mocked Telegram bot."""
    return DeliveryAgent(bot=mock_telegram_bot)


@pytest.fixture()
def orchestrator(
    task_agent: TaskAgent,
    retrieval_agent: RetrievalAgent,
    planner_agent: PlannerAgent,
    delivery_agent: DeliveryAgent,
) -> Orchestrator:
    """Fully wired Orchestrator with in-memory/mocked dependencies."""
    doc_agent = DocumentAgent(task_agent=task_agent)
    orch = Orchestrator(
        doc_agent=doc_agent,
        task_agent=task_agent,
        retrieval_agent=retrieval_agent,
        planner_agent=planner_agent,
        delivery_agent=delivery_agent,
    )
    # Set a default chat_id for send_reminder tests
    orch._chat_id = "test_chat_123"
    return orch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_txt_file(content: str) -> Path:
    """Write *content* to a temporary .txt file and return its path."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    )
    tmp.write(content)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# ingest_document integration tests
# ---------------------------------------------------------------------------


class TestIngestDocument:
    @pytest.mark.asyncio
    async def test_ingest_returns_task_count(self, orchestrator: Orchestrator) -> None:
        """ingest_document should return a dict with task_count > 0."""
        content = "Buy groceries\nCall the dentist\nFinish the report\n"
        txt_file = _make_txt_file(content)
        try:
            result = await orchestrator.ingest_document(str(txt_file), ".txt")
            assert isinstance(result, dict)
            assert result["task_count"] == 3
            assert result["file_path"] == str(txt_file)
        finally:
            txt_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_ingest_tasks_stored_in_db(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """After ingestion, tasks should be retrievable from the database."""
        content = "Task Alpha\nTask Beta\nTask Gamma\n"
        txt_file = _make_txt_file(content)
        try:
            await orchestrator.ingest_document(str(txt_file), ".txt")
            tasks = task_agent.get_tasks()
            descriptions = [t.description for t in tasks]
            assert "Task Alpha" in descriptions
            assert "Task Beta" in descriptions
            assert "Task Gamma" in descriptions
        finally:
            txt_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_ingest_tasks_embedded_in_chromadb(
        self, orchestrator: Orchestrator, retrieval_agent: RetrievalAgent
    ) -> None:
        """After ingestion, tasks should be searchable via ChromaDB."""
        content = "Write integration tests\nReview pull requests\n"
        txt_file = _make_txt_file(content)
        try:
            await orchestrator.ingest_document(str(txt_file), ".txt")
            hits = retrieval_agent.search("integration tests", top_k=5)
            assert len(hits) > 0
            descriptions = [h.task.description for h in hits]
            assert any("integration" in d.lower() or "tests" in d.lower() for d in descriptions)
        finally:
            txt_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_ingest_skips_empty_lines(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """Empty lines in the document should not produce tasks."""
        content = "Task One\n\n\nTask Two\n\n"
        txt_file = _make_txt_file(content)
        try:
            result = await orchestrator.ingest_document(str(txt_file), ".txt")
            assert result["task_count"] == 2
            tasks = task_agent.get_tasks()
            assert len(tasks) == 2
        finally:
            txt_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_ingest_real_sample_todo(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """Ingesting the real sample_todo.txt should produce multiple tasks."""
        sample_path = Path(__file__).parent.parent / "sample_docs" / "sample_todo.txt"
        result = await orchestrator.ingest_document(str(sample_path), ".txt")
        assert isinstance(result, dict)
        assert result["task_count"] > 0
        tasks = task_agent.get_tasks()
        assert len(tasks) > 0

    @pytest.mark.asyncio
    async def test_ingest_missing_file_returns_agent_error(
        self, orchestrator: Orchestrator
    ) -> None:
        """Ingesting a non-existent file should return an AgentError."""
        from agents.document_agent import AgentError

        result = await orchestrator.ingest_document("/nonexistent/path/file.txt", ".txt")
        assert isinstance(result, AgentError)
        assert result.error_type == "ParseError"

    @pytest.mark.asyncio
    async def test_ingest_tasks_have_pending_status(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """All tasks inserted during ingestion should have PENDING status."""
        content = "Pending task one\nPending task two\n"
        txt_file = _make_txt_file(content)
        try:
            await orchestrator.ingest_document(str(txt_file), ".txt")
            tasks = task_agent.get_tasks(status=TaskStatus.PENDING)
            assert len(tasks) == 2
        finally:
            txt_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# get_daily_plan integration tests
# ---------------------------------------------------------------------------


class TestGetDailyPlan:
    @pytest.mark.asyncio
    async def test_get_daily_plan_returns_daily_plan_output(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """get_daily_plan should return a DailyPlanOutput on success."""
        # Insert some pending tasks first
        task_agent.insert_task("Review pull requests")
        task_agent.insert_task("Write unit tests")

        result = await orchestrator.get_daily_plan(WorkingMode.PLAN)

        assert isinstance(result, DailyPlanOutput)
        assert len(result.tasks) >= 1
        assert len(result.reminders) >= 1
        assert len(result.tips) >= 1

    @pytest.mark.asyncio
    async def test_get_daily_plan_logs_interaction(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """get_daily_plan should log an interaction record after generating the plan."""
        task_agent.insert_task("Some task")

        await orchestrator.get_daily_plan(WorkingMode.FOCUS)

        interactions = task_agent.get_interactions()
        tool_names = [i.tool_name for i in interactions]
        assert "get_daily_plan" in tool_names

    @pytest.mark.asyncio
    async def test_get_daily_plan_interaction_contains_mode(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """The logged interaction should include the working mode."""
        task_agent.insert_task("Task for review")

        await orchestrator.get_daily_plan(WorkingMode.REVIEW)

        interactions = task_agent.get_interactions()
        plan_interactions = [i for i in interactions if i.tool_name == "get_daily_plan"]
        assert len(plan_interactions) >= 1
        assert "review" in plan_interactions[0].input_summary

    @pytest.mark.asyncio
    async def test_get_daily_plan_interaction_contains_task_count(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """The logged interaction should include the task count."""
        task_agent.insert_task("Task A")
        task_agent.insert_task("Task B")

        await orchestrator.get_daily_plan(WorkingMode.PLAN)

        interactions = task_agent.get_interactions()
        plan_interactions = [i for i in interactions if i.tool_name == "get_daily_plan"]
        assert len(plan_interactions) >= 1
        assert "task_count=2" in plan_interactions[0].input_summary

    @pytest.mark.asyncio
    async def test_get_daily_plan_with_no_tasks(
        self, orchestrator: Orchestrator
    ) -> None:
        """get_daily_plan should work even when there are no pending tasks."""
        result = await orchestrator.get_daily_plan(WorkingMode.PLAN)
        # With mocked Claude, should still return DailyPlanOutput
        assert isinstance(result, DailyPlanOutput)

    @pytest.mark.asyncio
    async def test_get_daily_plan_calls_claude_with_pending_tasks_only(
        self,
        orchestrator: Orchestrator,
        task_agent: TaskAgent,
        mock_anthropic_client: MagicMock,
    ) -> None:
        """Only PENDING tasks should be passed to the planner."""
        t1 = task_agent.insert_task("Pending task")
        t2 = task_agent.insert_task("Done task")
        task_agent.update_task_status(t2.id, TaskStatus.DONE)

        await orchestrator.get_daily_plan(WorkingMode.PLAN)

        # Claude should have been called once
        assert mock_anthropic_client.messages.create.call_count == 1
        call_args = mock_anthropic_client.messages.create.call_args
        messages = call_args.kwargs.get("messages", [])
        user_content = messages[0]["content"] if messages else ""
        # The pending task should appear in the prompt
        assert "Pending task" in user_content
        # The done task should NOT appear (plan mode excludes done tasks)
        assert "Done task" not in user_content

    @pytest.mark.asyncio
    async def test_get_daily_plan_focus_mode(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """Focus mode should work end-to-end and return DailyPlanOutput."""
        for i in range(5):
            task_agent.insert_task(f"Task {i}")

        result = await orchestrator.get_daily_plan(WorkingMode.FOCUS)

        assert isinstance(result, DailyPlanOutput)

    @pytest.mark.asyncio
    async def test_get_daily_plan_returns_agent_error_on_claude_failure(
        self,
        task_agent: TaskAgent,
        retrieval_agent: RetrievalAgent,
        delivery_agent: DeliveryAgent,
    ) -> None:
        """When Claude always fails, get_daily_plan should return an AgentError."""
        from agents.document_agent import AgentError

        # Build a planner that always fails
        bad_content = MagicMock()
        bad_content.text = "not valid json"
        bad_response = MagicMock()
        bad_response.content = [bad_content]
        mock_messages = MagicMock()
        mock_messages.create = AsyncMock(return_value=bad_response)
        bad_client = MagicMock()
        bad_client.messages = mock_messages

        failing_planner = PlannerAgent(client=bad_client)
        doc_agent = DocumentAgent(task_agent=task_agent)
        orch = Orchestrator(
            doc_agent=doc_agent,
            task_agent=task_agent,
            retrieval_agent=retrieval_agent,
            planner_agent=failing_planner,
            delivery_agent=delivery_agent,
        )

        task_agent.insert_task("Some task")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await orch.get_daily_plan(WorkingMode.PLAN)

        assert isinstance(result, AgentError)

        # Interaction should still be logged with failure outcome
        interactions = task_agent.get_interactions()
        plan_interactions = [i for i in interactions if i.tool_name == "get_daily_plan"]
        assert len(plan_interactions) >= 1
        assert plan_interactions[0].outcome == "failure"


# ---------------------------------------------------------------------------
# search_tasks integration tests
# ---------------------------------------------------------------------------


class TestSearchTasks:
    @pytest.mark.asyncio
    async def test_search_returns_results_dict(
        self, orchestrator: Orchestrator, task_agent: TaskAgent, retrieval_agent: RetrievalAgent
    ) -> None:
        """search_tasks should return a dict with a 'results' list."""
        task = task_agent.insert_task("Buy groceries at the supermarket")
        retrieval_agent.embed_and_upsert(task.id, task.description)

        result = await orchestrator.search_tasks("groceries", top_k=3)

        assert isinstance(result, dict)
        assert "results" in result
        assert isinstance(result["results"], list)

    @pytest.mark.asyncio
    async def test_search_result_shape(
        self, orchestrator: Orchestrator, task_agent: TaskAgent, retrieval_agent: RetrievalAgent
    ) -> None:
        """Each result should have task_id, description, and score fields."""
        task = task_agent.insert_task("Write documentation")
        retrieval_agent.embed_and_upsert(task.id, task.description)

        result = await orchestrator.search_tasks("documentation", top_k=1)

        assert len(result["results"]) >= 1
        hit = result["results"][0]
        assert "task_id" in hit
        assert "description" in hit
        assert "score" in hit

    @pytest.mark.asyncio
    async def test_search_logs_interaction(
        self, orchestrator: Orchestrator, task_agent: TaskAgent, retrieval_agent: RetrievalAgent
    ) -> None:
        """search_tasks should log an interaction record."""
        task = task_agent.insert_task("Some searchable task")
        retrieval_agent.embed_and_upsert(task.id, task.description)

        await orchestrator.search_tasks("searchable", top_k=5)

        interactions = task_agent.get_interactions()
        tool_names = [i.tool_name for i in interactions]
        assert "search_tasks" in tool_names


# ---------------------------------------------------------------------------
# log_interaction tests
# ---------------------------------------------------------------------------


class TestLogInteraction:
    def test_log_interaction_returns_status_logged(
        self, orchestrator: Orchestrator
    ) -> None:
        """log_interaction should return {'status': 'logged'}."""
        result = orchestrator.log_interaction("user_123", "opened the app")
        assert result == {"status": "logged"}

    def test_log_interaction_persists_record(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """log_interaction should persist an InteractionRecord to the DB."""
        orchestrator.log_interaction("user_abc", "searched for tasks")

        interactions = task_agent.get_interactions()
        assert len(interactions) >= 1
        # The user_id is stored as tool_name
        user_interactions = [i for i in interactions if i.tool_name == "user_abc"]
        assert len(user_interactions) == 1
        assert user_interactions[0].input_summary == "searched for tasks"

    def test_log_interaction_multiple_calls(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """Multiple log_interaction calls should each produce a separate record."""
        orchestrator.log_interaction("user_1", "action_1")
        orchestrator.log_interaction("user_2", "action_2")

        interactions = task_agent.get_interactions()
        tool_names = [i.tool_name for i in interactions]
        assert "user_1" in tool_names
        assert "user_2" in tool_names


# ---------------------------------------------------------------------------
# send_reminder tests
# ---------------------------------------------------------------------------


class TestSendReminder:
    @pytest.mark.asyncio
    async def test_send_reminder_returns_delivery_result(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """send_reminder should return a DeliveryResult on success."""
        from agents.delivery_agent import DeliveryResult

        task = task_agent.insert_task("Call the dentist")

        result = await orchestrator.send_reminder(task.id, "Don't forget!")

        assert isinstance(result, DeliveryResult)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_send_reminder_missing_task_returns_agent_error(
        self, orchestrator: Orchestrator
    ) -> None:
        """send_reminder with a non-existent task_id should return an AgentError."""
        from agents.document_agent import AgentError

        result = await orchestrator.send_reminder("nonexistent-task-id", "Hello!")

        assert isinstance(result, AgentError)
        assert result.error_type == "TaskNotFoundError"

    @pytest.mark.asyncio
    async def test_send_reminder_logs_interaction(
        self, orchestrator: Orchestrator, task_agent: TaskAgent
    ) -> None:
        """send_reminder should log an interaction record."""
        task = task_agent.insert_task("Water the plants")

        await orchestrator.send_reminder(task.id, "Time to water!")

        interactions = task_agent.get_interactions()
        tool_names = [i.tool_name for i in interactions]
        assert "send_reminder" in tool_names
