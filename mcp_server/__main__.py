"""
Entry point for the productivity-mcp MCP server.

Usage:
    python -m mcp_server

Initializes:
1. Configuration (from environment / .env)
2. Structured logging (loguru → JSON file)
3. SQLite database (creates tables if not present)
4. All agents and the Orchestrator
5. Runs the MCP server over stdio

The server communicates with MCP clients via stdin/stdout using the
JSON-RPC protocol defined by the Model Context Protocol specification.
"""

from __future__ import annotations

import asyncio
import sys

from config import settings
from db.init_db import init_db
from observability.logger import setup_logging


def _build_orchestrator():
    """Instantiate all agents and wire them into an Orchestrator."""
    from agents.delivery_agent import DeliveryAgent  # noqa: PLC0415
    from agents.document_agent import DocumentAgent  # noqa: PLC0415
    from agents.orchestrator import Orchestrator  # noqa: PLC0415
    from agents.planner_agent import PlannerAgent  # noqa: PLC0415
    from agents.retrieval_agent import RetrievalAgent  # noqa: PLC0415
    from agents.task_agent import TaskAgent  # noqa: PLC0415

    import anthropic  # noqa: PLC0415
    import telegram  # noqa: PLC0415

    # Initialize sub-agents
    task_agent = TaskAgent(db_path=settings.DB_PATH)
    retrieval_agent = RetrievalAgent(persist_dir=settings.CHROMA_PERSIST_DIR)
    doc_agent = DocumentAgent(task_agent=task_agent)

    anthropic_client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    planner_agent = PlannerAgent(client=anthropic_client)

    telegram_bot = telegram.Bot(token=settings.TELEGRAM_BOT_TOKEN)
    delivery_agent = DeliveryAgent(bot=telegram_bot)

    orchestrator = Orchestrator(
        doc_agent=doc_agent,
        task_agent=task_agent,
        retrieval_agent=retrieval_agent,
        planner_agent=planner_agent,
        delivery_agent=delivery_agent,
    )
    # Attach the configured chat_id so send_reminder can use it
    orchestrator._chat_id = settings.TELEGRAM_CHAT_ID

    return orchestrator, task_agent


async def _run_server() -> None:
    """Initialize everything and run the MCP server over stdio."""
    from mcp.server.stdio import stdio_server  # noqa: PLC0415
    from mcp_server.server import app, set_orchestrator, set_task_agent  # noqa: PLC0415

    orchestrator, task_agent = _build_orchestrator()
    set_orchestrator(orchestrator)
    set_task_agent(task_agent)

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


def main() -> None:
    """Configure the system and start the MCP server."""
    # 1. Set up structured logging
    setup_logging(settings.LOG_PATH)

    # 2. Initialize the database (idempotent — uses IF NOT EXISTS)
    init_db(settings.DB_PATH)

    # 3. Run the async server
    try:
        asyncio.run(_run_server())
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        from loguru import logger  # noqa: PLC0415
        logger.error(
            "mcp_server_fatal_error",
            exception_type=type(exc).__name__,
            exception_message=str(exc),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
