"""
Delivery Agent — formats and sends Telegram messages for the productivity-mcp system.

Provides:
- format_daily_plan(plan): converts a DailyPlanOutput to Telegram Markdown text
- _split_message(text, limit): splits text into segments each ≤ limit characters
- send_message(text, chat_id): sends text to a Telegram chat via python-telegram-bot v20

On Telegram API failure: logs at ERROR level via loguru and returns a structured AgentError.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Union

from loguru import logger
from pydantic import BaseModel
from telegram import Bot
from telegram.error import TelegramError

from guardrails.models import DailyPlanOutput

if TYPE_CHECKING:
    from agents.task_agent import InteractionRecord, TaskAgent


# ---------------------------------------------------------------------------
# Result / Error models
# ---------------------------------------------------------------------------


class AgentError(BaseModel):
    """Structured error returned by agents instead of raising exceptions."""

    error_type: str    # e.g. "TelegramDeliveryError"
    component: str     # e.g. "Delivery_Agent"
    message: str       # human-readable description
    detail: dict       # error-specific fields
    timestamp: str     # ISO-8601 UTC


class DeliveryResult(BaseModel):
    """Structured result returned by DeliveryAgent.send_message on success."""

    success: bool
    message_count: int
    chat_id: str


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

SendResult = Union[DeliveryResult, AgentError]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TELEGRAM_LIMIT = 4096


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# DeliveryAgent
# ---------------------------------------------------------------------------


class DeliveryAgent:
    """Formats and delivers messages via the Telegram Bot API.

    Parameters
    ----------
    bot:
        A ``telegram.Bot`` instance.  Injected for testability.
    task_agent:
        An optional ``TaskAgent`` instance.  When provided, an
        ``InteractionRecord`` is inserted after each successful
        ``send_message`` call.
    """

    def __init__(self, bot: Bot, task_agent: "TaskAgent | None" = None) -> None:
        self._bot = bot
        self._task_agent = task_agent

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def format_daily_plan(self, plan: DailyPlanOutput) -> str:
        """Convert a ``DailyPlanOutput`` to a Telegram Markdown-formatted string.

        Produces three sections with bold headers:
        - *Tasks*
        - *Reminders*
        - *Tips*

        Parameters
        ----------
        plan:
            A validated ``DailyPlanOutput`` instance.

        Returns
        -------
        str
            A human-readable Telegram Markdown string.
        """
        lines: list[str] = []

        # Tasks section
        lines.append("*Tasks*")
        for task in plan.tasks:
            lines.append(f"• {task}")

        lines.append("")  # blank line between sections

        # Reminders section
        lines.append("*Reminders*")
        for reminder in plan.reminders:
            lines.append(f"• {reminder}")

        lines.append("")  # blank line between sections

        # Tips section
        lines.append("*Tips*")
        for tip in plan.tips:
            lines.append(f"• {tip}")

        return "\n".join(lines)

    def _split_message(self, text: str, limit: int = _TELEGRAM_LIMIT) -> list[str]:
        """Split *text* into segments each no longer than *limit* characters.

        If ``len(text) <= limit``, returns a single-element list containing
        the original text unchanged.

        Parameters
        ----------
        text:
            The text to split.
        limit:
            Maximum number of characters per segment (default 4096).

        Returns
        -------
        list[str]
            A list of segments, each with ``len(segment) <= limit``.
        """
        if len(text) <= limit:
            return [text]

        segments: list[str] = []
        start = 0
        while start < len(text):
            segments.append(text[start : start + limit])
            start += limit
        return segments

    async def send_message(self, text: str, chat_id: str) -> SendResult:
        """Send *text* to the Telegram chat identified by *chat_id*.

        Splits the text into segments of at most 4,096 characters and sends
        each segment sequentially.  On ``TelegramError``, logs at ERROR level
        and returns a structured ``AgentError``.

        Parameters
        ----------
        text:
            The message text to send (may be Telegram Markdown).
        chat_id:
            The Telegram chat identifier.

        Returns
        -------
        DeliveryResult
            On success, with ``success=True`` and the number of segments sent.
        AgentError
            On Telegram API failure.
        """
        segments = self._split_message(text)
        sent_count = 0

        try:
            for segment in segments:
                await self._bot.send_message(
                    chat_id=chat_id,
                    text=segment,
                    parse_mode="Markdown",
                )
                sent_count += 1
        except TelegramError as exc:
            logger.error(
                "telegram_delivery_error",
                component="Delivery_Agent",
                chat_id=f"...{str(chat_id)[-4:]}",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return AgentError(
                error_type="TelegramDeliveryError",
                component="Delivery_Agent",
                message=f"Failed to send Telegram message: {exc}",
                detail={
                    "chat_id": chat_id,
                    "error": str(exc),
                    "segments_sent": sent_count,
                    "total_segments": len(segments),
                },
                timestamp=_utc_now_iso(),
            )

        timestamp = _utc_now_iso()

        # Log interaction on success if task_agent is available
        if self._task_agent is not None:
            from agents.task_agent import InteractionRecord  # noqa: PLC0415
            input_summary = f"message_type=telegram, chat_id={str(chat_id)[-4:]}, timestamp={timestamp}"
            record = InteractionRecord(
                id=str(uuid.uuid4()),
                tool_name="send_message",
                input_summary=input_summary[:500],
                outcome="success",
                created_at=datetime.now(timezone.utc),
            )
            self._task_agent.log_interaction(record)

        return DeliveryResult(
            success=True,
            message_count=len(segments),
            chat_id=chat_id,
        )