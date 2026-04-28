"""
MCP Server for productivity-mcp.

Registers five tools via the Anthropic `mcp` Python SDK (v1.3.0):
  - ingest_document
  - get_daily_plan
  - search_tasks
  - send_reminder
  - log_interaction

Each tool handler:
1. Instantiates the corresponding Pydantic input model.
2. On PydanticValidationError: returns a structured error dict WITHOUT calling Orchestrator.
3. On success: calls the appropriate Orchestrator method and returns the result as a dict.
4. Logs the interaction via TaskAgent.log_interaction with tool name, input summary, outcome.

The Orchestrator and TaskAgent are module-level singletons injected via
`set_orchestrator()` and `set_task_agent()` (called from __main__.py).
This design allows tests to inject mocks without importing config.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import mcp.types as types
from mcp.server import Server
from pydantic import ValidationError as PydanticValidationError

from guardrails.models import (
    GetDailyPlanInput,
    IngestDocumentInput,
    LogInteractionInput,
    SearchTasksInput,
    SendReminderInput,
)

# ---------------------------------------------------------------------------
# Server instance
# ---------------------------------------------------------------------------

app = Server("productivity-mcp")

# ---------------------------------------------------------------------------
# Module-level singletons (injected from __main__.py or tests)
# ---------------------------------------------------------------------------

_orchestrator: Any = None
_task_agent: Any = None


def set_orchestrator(orchestrator: Any) -> None:
    """Inject the Orchestrator singleton (called from __main__.py or tests)."""
    global _orchestrator
    _orchestrator = orchestrator


def set_task_agent(task_agent: Any) -> None:
    """Inject the TaskAgent singleton (called from __main__.py or tests)."""
    global _task_agent
    _task_agent = task_agent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _log_interaction(tool_name: str, input_summary: str, outcome: str) -> None:
    """Persist an InteractionRecord via the module-level TaskAgent (if set)."""
    if _task_agent is None:
        return
    from agents.task_agent import InteractionRecord  # noqa: PLC0415
    record = InteractionRecord(
        id=str(uuid.uuid4()),
        tool_name=tool_name,
        input_summary=input_summary[:500],
        outcome=outcome,
        created_at=_utc_now(),
    )
    _task_agent.log_interaction(record)


def _result_to_dict(result: Any) -> dict:
    """Convert an Orchestrator result to a plain dict."""
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "__dict__"):
        return vars(result)
    return {"result": str(result)}


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

_TOOLS = [
    types.Tool(
        name="ingest_document",
        description="Ingest a document file and extract tasks from it.",
        inputSchema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document file."},
                "file_type": {
                    "type": "string",
                    "description": "File extension: .txt, .md, .pdf, .png, .jpg, or .jpeg",
                    "enum": [".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"],
                },
            },
            "required": ["file_path", "file_type"],
        },
    ),
    types.Tool(
        name="get_daily_plan",
        description="Generate a daily plan based on pending tasks and working mode.",
        inputSchema={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "description": "Working mode: focus, plan, or review.",
                    "enum": ["focus", "plan", "review"],
                },
            },
            "required": ["mode"],
        },
    ),
    types.Tool(
        name="search_tasks",
        description="Search tasks using a natural language query.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language search query."},
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results to return.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="send_reminder",
        description="Send a reminder for a specific task via Telegram.",
        inputSchema={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "UUID of the task to remind about."},
                "message": {"type": "string", "description": "Reminder message text."},
            },
            "required": ["task_id", "message"],
        },
    ),
    types.Tool(
        name="log_interaction",
        description="Log a user interaction to the database.",
        inputSchema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "Identifier of the user."},
                "action": {"type": "string", "description": "Description of the action."},
            },
            "required": ["user_id", "action"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Return the list of all registered tools."""
    return _TOOLS


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    """Dispatch a tool call by name and return the result as TextContent."""
    result = await _dispatch_tool(name, arguments)
    return [types.TextContent(type="text", text=json.dumps(result))]


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

async def _dispatch_tool(name: str, arguments: dict) -> dict:
    """Route a tool call to the appropriate handler."""
    handlers = {
        "ingest_document": _handle_ingest_document,
        "get_daily_plan": _handle_get_daily_plan,
        "search_tasks": _handle_search_tasks,
        "send_reminder": _handle_send_reminder,
        "log_interaction": _handle_log_interaction,
    }
    handler = handlers.get(name)
    if handler is None:
        return {"error": "UnknownTool", "detail": f"No tool named {name!r}"}
    return await handler(arguments)


# ---------------------------------------------------------------------------
# Individual tool handlers
# ---------------------------------------------------------------------------

async def _handle_ingest_document(arguments: dict) -> dict:
    """Handle the ingest_document tool call."""
    tool_name = "ingest_document"
    input_summary = f"file_path={arguments.get('file_path', '')}, file_type={arguments.get('file_type', '')}"

    # 1. Validate input
    try:
        validated = IngestDocumentInput(**arguments)
    except PydanticValidationError as exc:
        _log_interaction(tool_name, input_summary, "failure")
        return {"error": "ValidationError", "detail": str(exc)}

    # 2. Call Orchestrator
    try:
        result = await _orchestrator.ingest_document(
            validated.file_path, validated.file_type
        )
        outcome = "success"
        response = _result_to_dict(result)
    except Exception as exc:  # noqa: BLE001
        outcome = "failure"
        response = {"error": "OrchestratorError", "detail": str(exc)}

    # 3. Log interaction
    _log_interaction(tool_name, input_summary, outcome)
    return response


async def _handle_get_daily_plan(arguments: dict) -> dict:
    """Handle the get_daily_plan tool call."""
    tool_name = "get_daily_plan"
    input_summary = f"mode={arguments.get('mode', '')}"

    # 1. Validate input
    try:
        validated = GetDailyPlanInput(**arguments)
    except PydanticValidationError as exc:
        _log_interaction(tool_name, input_summary, "failure")
        return {"error": "ValidationError", "detail": str(exc)}

    # 2. Call Orchestrator
    try:
        result = await _orchestrator.get_daily_plan(validated.mode)
        outcome = "success"
        response = _result_to_dict(result)
    except Exception as exc:  # noqa: BLE001
        outcome = "failure"
        response = {"error": "OrchestratorError", "detail": str(exc)}

    # 3. Log interaction
    _log_interaction(tool_name, input_summary, outcome)
    return response


async def _handle_search_tasks(arguments: dict) -> dict:
    """Handle the search_tasks tool call."""
    tool_name = "search_tasks"
    input_summary = f"query={arguments.get('query', '')[:200]}, top_k={arguments.get('top_k', 5)}"

    # 1. Validate input
    try:
        validated = SearchTasksInput(**arguments)
    except PydanticValidationError as exc:
        _log_interaction(tool_name, input_summary, "failure")
        return {"error": "ValidationError", "detail": str(exc)}

    # 2. Call Orchestrator
    try:
        result = await _orchestrator.search_tasks(validated.query, validated.top_k)
        outcome = "success"
        response = _result_to_dict(result)
    except Exception as exc:  # noqa: BLE001
        outcome = "failure"
        response = {"error": "OrchestratorError", "detail": str(exc)}

    # 3. Log interaction
    _log_interaction(tool_name, input_summary, outcome)
    return response


async def _handle_send_reminder(arguments: dict) -> dict:
    """Handle the send_reminder tool call."""
    tool_name = "send_reminder"
    input_summary = f"task_id={arguments.get('task_id', '')}, message={arguments.get('message', '')[:100]}"

    # 1. Validate input
    try:
        validated = SendReminderInput(**arguments)
    except PydanticValidationError as exc:
        _log_interaction(tool_name, input_summary, "failure")
        return {"error": "ValidationError", "detail": str(exc)}

    # 2. Call Orchestrator
    try:
        result = await _orchestrator.send_reminder(validated.task_id, validated.message)
        outcome = "success"
        response = _result_to_dict(result)
    except Exception as exc:  # noqa: BLE001
        outcome = "failure"
        response = {"error": "OrchestratorError", "detail": str(exc)}

    # 3. Log interaction
    _log_interaction(tool_name, input_summary, outcome)
    return response


async def _handle_log_interaction(arguments: dict) -> dict:
    """Handle the log_interaction tool call."""
    tool_name = "log_interaction"
    input_summary = f"user_id={arguments.get('user_id', '')}, action={arguments.get('action', '')[:100]}"

    # 1. Validate input
    try:
        validated = LogInteractionInput(**arguments)
    except PydanticValidationError as exc:
        _log_interaction(tool_name, input_summary, "failure")
        return {"error": "ValidationError", "detail": str(exc)}

    # 2. Call Orchestrator
    try:
        result = _orchestrator.log_interaction(validated.user_id, validated.action)
        outcome = "success"
        response = _result_to_dict(result)
    except Exception as exc:  # noqa: BLE001
        outcome = "failure"
        response = {"error": "OrchestratorError", "detail": str(exc)}

    # 3. Log interaction
    _log_interaction(tool_name, input_summary, outcome)
    return response
