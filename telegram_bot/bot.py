"""
Telegram Bot — command handlers for the productivity-mcp system.

Registers the following commands:
  /start   — welcome message listing all available commands
  /plan    — generate a daily plan in PLAN mode
  /focus   — generate a daily plan in FOCUS mode
  /review  — generate a daily plan in REVIEW mode
  /ingest  — ingest a document by file path

The Orchestrator and DeliveryAgent are injected via create_application() so
that this module remains fully testable without live credentials.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

from agents.delivery_agent import DeliveryAgent
from agents.orchestrator import Orchestrator
from guardrails.models import WorkingMode

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# File-type detection helper
# ---------------------------------------------------------------------------

_SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"}


def _detect_file_type(file_path: str) -> str:
    """Return the file extension for *file_path*, defaulting to '.txt' if unknown."""
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    return ext if ext in _SUPPORTED_EXTENSIONS else ".txt"


# ---------------------------------------------------------------------------
# Welcome message
# ---------------------------------------------------------------------------

_WELCOME_MESSAGE = (
    "👋 *Welcome to the Productivity Assistant Bot!*\n\n"
    "Here are the available commands:\n\n"
    "• /start — Show this welcome message\n"
    "• /plan — Generate a full daily plan covering all pending tasks\n"
    "• /focus — Generate a focused plan limited to the 3 highest-priority tasks\n"
    "• /review — Generate a plan with a summary of completed tasks\n"
    "• /ingest <file\\_path> — Ingest a document and extract tasks from it\n\n"
    "Get started by sending /plan to see your tasks for today!"
)

# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a welcome message listing all available commands."""
    await update.message.reply_text(_WELCOME_MESSAGE, parse_mode="Markdown")


async def cmd_plan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate a daily plan in PLAN mode and send the formatted result."""
    orchestrator: Orchestrator = context.bot_data["orchestrator"]
    delivery_agent: DeliveryAgent = context.bot_data["delivery_agent"]

    plan = await orchestrator.get_daily_plan(WorkingMode.PLAN)
    formatted = delivery_agent.format_daily_plan(plan)
    await update.message.reply_text(formatted, parse_mode="Markdown")


async def cmd_focus(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate a daily plan in FOCUS mode and send the formatted result."""
    orchestrator: Orchestrator = context.bot_data["orchestrator"]
    delivery_agent: DeliveryAgent = context.bot_data["delivery_agent"]

    plan = await orchestrator.get_daily_plan(WorkingMode.FOCUS)
    formatted = delivery_agent.format_daily_plan(plan)
    await update.message.reply_text(formatted, parse_mode="Markdown")


async def cmd_review(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate a daily plan in REVIEW mode and send the formatted result."""
    orchestrator: Orchestrator = context.bot_data["orchestrator"]
    delivery_agent: DeliveryAgent = context.bot_data["delivery_agent"]

    plan = await orchestrator.get_daily_plan(WorkingMode.REVIEW)
    formatted = delivery_agent.format_daily_plan(plan)
    await update.message.reply_text(formatted, parse_mode="Markdown")


async def cmd_ingest(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Ingest a document by file path and send a confirmation with task count.

    Usage: /ingest <file_path>

    If no file path is provided, replies with usage instructions.
    """
    if not context.args:
        await update.message.reply_text(
            "Usage: /ingest <file\\_path>\n\n"
            "Example: /ingest /home/user/todo.txt",
            parse_mode="Markdown",
        )
        return

    file_path = context.args[0]
    file_type = _detect_file_type(file_path)

    orchestrator: Orchestrator = context.bot_data["orchestrator"]
    result = await orchestrator.ingest_document(file_path, file_type)

    task_count = result.get("task_count", 0) if isinstance(result, dict) else 0
    await update.message.reply_text(
        f"✅ Document ingested successfully!\n"
        f"Extracted *{task_count}* task(s) from `{file_path}`.",
        parse_mode="Markdown",
    )


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_application(
    orchestrator: Orchestrator,
    delivery_agent: DeliveryAgent,
    token: str,
) -> Application:
    """Build and return a configured ``Application`` with all handlers registered.

    Parameters
    ----------
    orchestrator:
        The central ``Orchestrator`` instance.
    delivery_agent:
        The ``DeliveryAgent`` instance used for formatting plans.
    token:
        The Telegram bot token.

    Returns
    -------
    Application
        A fully configured ``python-telegram-bot`` v20 ``Application``.
    """
    app = Application.builder().token(token).build()

    # Store injected dependencies in bot_data so handlers can access them
    app.bot_data["orchestrator"] = orchestrator
    app.bot_data["delivery_agent"] = delivery_agent

    # Register command handlers
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("plan", cmd_plan))
    app.add_handler(CommandHandler("focus", cmd_focus))
    app.add_handler(CommandHandler("review", cmd_review))
    app.add_handler(CommandHandler("ingest", cmd_ingest))

    return app
