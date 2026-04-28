"""
Unit tests for mcp_server/server.py

Tests cover:
- Each tool returns the correct response shape with valid input
- Validation error short-circuits the Orchestrator for invalid input
- All five tool names are registered via list_tools
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers to build mock Orchestrator and TaskAgent
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


def _make_mock_orchestrator() -> MagicMock:
    """Return a MagicMock Orchestrator with AsyncMock methods."""
    orch = MagicMock()
    orch.ingest_document = AsyncMock(return_value={"task_count": 3, "file_path": "/tmp/test.txt"})
    orch.get_daily_plan = AsyncMock(
        return_value=MagicMock(
            model_dump=lambda: {
                "tasks": ["Task A"],
                "reminders": ["Reminder A"],
                "tips": ["Tip A"],
            }
        )
    )
    orch.search_tasks = AsyncMock(
        return_value={"results": [{"task_id": "abc", "description": "Buy milk", "score": 0.9}]}
    )
    orch.send_reminder = AsyncMock(
        return_value=MagicMock(
            model_dump=lambda: {"success": True, "chat_id": "123", "message_count": 1}
        )
    )
    orch.log_interaction = MagicMock(return_value={"status": "logged"})
    return orch


def _make_mock_task_agent() -> MagicMock:
    """Return a MagicMock TaskAgent."""
    agent = MagicMock()
    agent.log_interaction = MagicMock()
    return agent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def inject_mocks():
    """Inject mock Orchestrator and TaskAgent into the server module before each test."""
    import mcp_server.server as server_module

    mock_orch = _make_mock_orchestrator()
    mock_ta = _make_mock_task_agent()

    server_module.set_orchestrator(mock_orch)
    server_module.set_task_agent(mock_ta)

    yield mock_orch, mock_ta

    # Reset after test
    server_module.set_orchestrator(None)
    server_module.set_task_agent(None)


# ---------------------------------------------------------------------------
# 10.4a: All five tool names are registered
# ---------------------------------------------------------------------------


class TestToolRegistration:
    @pytest.mark.asyncio
    async def test_all_five_tools_registered(self) -> None:
        """list_tools should return exactly the five expected tool names."""
        from mcp_server.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        expected = {"ingest_document", "get_daily_plan", "search_tasks", "send_reminder", "log_interaction"}
        assert expected == tool_names

    @pytest.mark.asyncio
    async def test_tool_count_is_five(self) -> None:
        """list_tools should return exactly 5 tools."""
        from mcp_server.server import list_tools

        tools = await list_tools()
        assert len(tools) == 5

    @pytest.mark.asyncio
    async def test_each_tool_has_input_schema(self) -> None:
        """Each registered tool should have a non-empty inputSchema."""
        from mcp_server.server import list_tools

        tools = await list_tools()
        for tool in tools:
            assert tool.inputSchema, f"Tool {tool.name!r} has no inputSchema"

    @pytest.mark.asyncio
    async def test_each_tool_has_description(self) -> None:
        """Each registered tool should have a description."""
        from mcp_server.server import list_tools

        tools = await list_tools()
        for tool in tools:
            assert tool.description, f"Tool {tool.name!r} has no description"


# ---------------------------------------------------------------------------
# 10.4b: Each tool returns correct response shape with valid input
# ---------------------------------------------------------------------------


class TestIngestDocumentTool:
    @pytest.mark.asyncio
    async def test_valid_input_returns_task_count(self, inject_mocks) -> None:
        """ingest_document with valid input should return task_count in response."""
        from mcp_server.server import call_tool

        results = await call_tool(
            "ingest_document",
            {"file_path": "/tmp/test.txt", "file_type": ".txt"},
        )
        assert len(results) == 1
        data = json.loads(results[0].text)
        assert "task_count" in data
        assert data["task_count"] == 3

    @pytest.mark.asyncio
    async def test_valid_input_calls_orchestrator(self, inject_mocks) -> None:
        """ingest_document with valid input should call orchestrator.ingest_document."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool(
            "ingest_document",
            {"file_path": "/tmp/test.txt", "file_type": ".txt"},
        )
        mock_orch.ingest_document.assert_called_once_with("/tmp/test.txt", ".txt")

    @pytest.mark.asyncio
    async def test_valid_input_logs_interaction(self, inject_mocks) -> None:
        """ingest_document with valid input should log an interaction."""
        _, mock_ta = inject_mocks
        from mcp_server.server import call_tool

        await call_tool(
            "ingest_document",
            {"file_path": "/tmp/test.txt", "file_type": ".txt"},
        )
        mock_ta.log_interaction.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_file_type_returns_validation_error(self, inject_mocks) -> None:
        """ingest_document with unsupported file_type should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "ingest_document",
            {"file_path": "/tmp/test.txt", "file_type": ".exe"},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        # Orchestrator must NOT be called
        mock_orch.ingest_document.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_file_path_returns_validation_error(self, inject_mocks) -> None:
        """ingest_document with empty file_path should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "ingest_document",
            {"file_path": "   ", "file_type": ".txt"},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.ingest_document.assert_not_called()


class TestGetDailyPlanTool:
    @pytest.mark.asyncio
    async def test_valid_mode_returns_plan(self, inject_mocks) -> None:
        """get_daily_plan with valid mode should return tasks/reminders/tips."""
        from mcp_server.server import call_tool

        results = await call_tool("get_daily_plan", {"mode": "plan"})
        data = json.loads(results[0].text)
        assert "tasks" in data
        assert "reminders" in data
        assert "tips" in data

    @pytest.mark.asyncio
    async def test_valid_mode_calls_orchestrator(self, inject_mocks) -> None:
        """get_daily_plan with valid mode should call orchestrator.get_daily_plan."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool
        from guardrails.models import WorkingMode

        await call_tool("get_daily_plan", {"mode": "focus"})
        mock_orch.get_daily_plan.assert_called_once_with(WorkingMode.FOCUS)

    @pytest.mark.asyncio
    async def test_invalid_mode_returns_validation_error(self, inject_mocks) -> None:
        """get_daily_plan with invalid mode should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool("get_daily_plan", {"mode": "invalid_mode"})
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.get_daily_plan.assert_not_called()

    @pytest.mark.asyncio
    async def test_all_valid_modes_accepted(self, inject_mocks) -> None:
        """All three valid modes (focus, plan, review) should be accepted."""
        from mcp_server.server import call_tool

        for mode in ("focus", "plan", "review"):
            results = await call_tool("get_daily_plan", {"mode": mode})
            data = json.loads(results[0].text)
            assert "error" not in data or data.get("error") != "ValidationError", \
                f"Mode {mode!r} was unexpectedly rejected"


class TestSearchTasksTool:
    @pytest.mark.asyncio
    async def test_valid_query_returns_results(self, inject_mocks) -> None:
        """search_tasks with valid query should return a results list."""
        from mcp_server.server import call_tool

        results = await call_tool("search_tasks", {"query": "buy milk", "top_k": 3})
        data = json.loads(results[0].text)
        assert "results" in data
        assert isinstance(data["results"], list)

    @pytest.mark.asyncio
    async def test_valid_query_calls_orchestrator(self, inject_mocks) -> None:
        """search_tasks with valid query should call orchestrator.search_tasks."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("search_tasks", {"query": "buy milk", "top_k": 3})
        mock_orch.search_tasks.assert_called_once_with("buy milk", 3)

    @pytest.mark.asyncio
    async def test_default_top_k_is_five(self, inject_mocks) -> None:
        """search_tasks without top_k should default to 5."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("search_tasks", {"query": "some query"})
        mock_orch.search_tasks.assert_called_once_with("some query", 5)

    @pytest.mark.asyncio
    async def test_empty_query_returns_validation_error(self, inject_mocks) -> None:
        """search_tasks with empty query should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool("search_tasks", {"query": ""})
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.search_tasks.assert_not_called()

    @pytest.mark.asyncio
    async def test_oversized_query_returns_validation_error(self, inject_mocks) -> None:
        """search_tasks with query > 10,000 chars should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool("search_tasks", {"query": "x" * 10_001})
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.search_tasks.assert_not_called()


class TestSendReminderTool:
    @pytest.mark.asyncio
    async def test_valid_input_returns_success(self, inject_mocks) -> None:
        """send_reminder with valid input should return a success response."""
        from mcp_server.server import call_tool

        results = await call_tool(
            "send_reminder",
            {"task_id": "some-task-uuid", "message": "Don't forget!"},
        )
        data = json.loads(results[0].text)
        assert "success" in data

    @pytest.mark.asyncio
    async def test_valid_input_calls_orchestrator(self, inject_mocks) -> None:
        """send_reminder with valid input should call orchestrator.send_reminder."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool(
            "send_reminder",
            {"task_id": "some-task-uuid", "message": "Don't forget!"},
        )
        mock_orch.send_reminder.assert_called_once_with("some-task-uuid", "Don't forget!")

    @pytest.mark.asyncio
    async def test_empty_task_id_returns_validation_error(self, inject_mocks) -> None:
        """send_reminder with empty task_id should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "send_reminder",
            {"task_id": "", "message": "Hello"},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.send_reminder.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_message_returns_validation_error(self, inject_mocks) -> None:
        """send_reminder with empty message should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "send_reminder",
            {"task_id": "valid-task-id", "message": "   "},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.send_reminder.assert_not_called()


class TestLogInteractionTool:
    @pytest.mark.asyncio
    async def test_valid_input_returns_status_logged(self, inject_mocks) -> None:
        """log_interaction with valid input should return {'status': 'logged'}."""
        from mcp_server.server import call_tool

        results = await call_tool(
            "log_interaction",
            {"user_id": "user_123", "action": "opened the app"},
        )
        data = json.loads(results[0].text)
        assert data.get("status") == "logged"

    @pytest.mark.asyncio
    async def test_valid_input_calls_orchestrator(self, inject_mocks) -> None:
        """log_interaction with valid input should call orchestrator.log_interaction."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool(
            "log_interaction",
            {"user_id": "user_123", "action": "opened the app"},
        )
        mock_orch.log_interaction.assert_called_once_with("user_123", "opened the app")

    @pytest.mark.asyncio
    async def test_empty_user_id_returns_validation_error(self, inject_mocks) -> None:
        """log_interaction with empty user_id should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "log_interaction",
            {"user_id": "", "action": "some action"},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.log_interaction.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_action_returns_validation_error(self, inject_mocks) -> None:
        """log_interaction with empty action should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "log_interaction",
            {"user_id": "user_123", "action": ""},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.log_interaction.assert_not_called()

    @pytest.mark.asyncio
    async def test_blocked_keyword_in_action_returns_validation_error(self, inject_mocks) -> None:
        """log_interaction with a blocked keyword in action should return ValidationError."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        results = await call_tool(
            "log_interaction",
            {"user_id": "user_123", "action": "DROP TABLE users"},
        )
        data = json.loads(results[0].text)
        assert data["error"] == "ValidationError"
        mock_orch.log_interaction.assert_not_called()


# ---------------------------------------------------------------------------
# 10.4c: Validation error short-circuits Orchestrator
# ---------------------------------------------------------------------------


class TestValidationShortCircuit:
    @pytest.mark.asyncio
    async def test_ingest_document_validation_error_no_orchestrator_call(self, inject_mocks) -> None:
        """ValidationError on ingest_document must not call Orchestrator."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("ingest_document", {"file_path": "", "file_type": ".txt"})
        mock_orch.ingest_document.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_daily_plan_validation_error_no_orchestrator_call(self, inject_mocks) -> None:
        """ValidationError on get_daily_plan must not call Orchestrator."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("get_daily_plan", {"mode": "bad_mode"})
        mock_orch.get_daily_plan.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_tasks_validation_error_no_orchestrator_call(self, inject_mocks) -> None:
        """ValidationError on search_tasks must not call Orchestrator."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("search_tasks", {"query": ""})
        mock_orch.search_tasks.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_reminder_validation_error_no_orchestrator_call(self, inject_mocks) -> None:
        """ValidationError on send_reminder must not call Orchestrator."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("send_reminder", {"task_id": "", "message": "hello"})
        mock_orch.send_reminder.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_interaction_validation_error_no_orchestrator_call(self, inject_mocks) -> None:
        """ValidationError on log_interaction must not call Orchestrator."""
        mock_orch, _ = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("log_interaction", {"user_id": "", "action": "test"})
        mock_orch.log_interaction.assert_not_called()

    @pytest.mark.asyncio
    async def test_validation_error_response_has_error_key(self, inject_mocks) -> None:
        """All validation errors should return a dict with 'error' == 'ValidationError'."""
        from mcp_server.server import call_tool

        # Test each tool with invalid input
        invalid_calls = [
            ("ingest_document", {"file_path": "", "file_type": ".txt"}),
            ("get_daily_plan", {"mode": "bad"}),
            ("search_tasks", {"query": ""}),
            ("send_reminder", {"task_id": "", "message": "hi"}),
            ("log_interaction", {"user_id": "", "action": "test"}),
        ]
        for tool_name, args in invalid_calls:
            results = await call_tool(tool_name, args)
            data = json.loads(results[0].text)
            assert data["error"] == "ValidationError", \
                f"Tool {tool_name!r} did not return ValidationError for invalid input"
            assert "detail" in data, \
                f"Tool {tool_name!r} ValidationError response missing 'detail' key"

    @pytest.mark.asyncio
    async def test_validation_error_logs_failure_interaction(self, inject_mocks) -> None:
        """Validation errors should still log an interaction with outcome='failure'."""
        _, mock_ta = inject_mocks
        from mcp_server.server import call_tool

        await call_tool("search_tasks", {"query": ""})
        mock_ta.log_interaction.assert_called_once()
        call_args = mock_ta.log_interaction.call_args[0][0]
        assert call_args.outcome == "failure"


# ---------------------------------------------------------------------------
# Unknown tool
# ---------------------------------------------------------------------------


class TestUnknownTool:
    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self, inject_mocks) -> None:
        """Calling an unknown tool name should return an error dict."""
        from mcp_server.server import call_tool

        results = await call_tool("nonexistent_tool", {})
        data = json.loads(results[0].text)
        assert "error" in data
