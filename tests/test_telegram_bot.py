"""
Unit tests for telegram_bot/bot.py

Tests cover each command handler with mocked Orchestrator, DeliveryAgent,
and Telegram Update/Context objects.

Validates:
- /start sends a welcome message listing all commands
- /plan calls orchestrator.get_daily_plan(WorkingMode.PLAN) and replies with formatted plan
- /focus calls orchestrator.get_daily_plan(WorkingMode.FOCUS) and replies with formatted plan
- /review calls orchestrator.get_daily_plan(WorkingMode.REVIEW) and replies with formatted plan
- /ingest with a file path calls orchestrator.ingest_document and sends confirmation
- /ingest without arguments sends usage instructions
- /ingest detects file type from extension; defaults to .txt for unknown extensions
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from guardrails.models import DailyPlanOutput, WorkingMode
from telegram_bot.bot import (
    _detect_file_type,
    cmd_focus,
    cmd_ingest,
    cmd_plan,
    cmd_review,
    cmd_start,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_update() -> MagicMock:
    """Return a mock telegram.Update with an async reply_text on message."""
    update = MagicMock()
    update.message = MagicMock()
    update.message.reply_text = AsyncMock()
    return update


def _make_context(
    orchestrator: MagicMock | None = None,
    delivery_agent: MagicMock | None = None,
    args: list[str] | None = None,
) -> MagicMock:
    """Return a mock telegram.ext.ContextTypes.DEFAULT_TYPE."""
    context = MagicMock()
    context.bot_data = {
        "orchestrator": orchestrator or MagicMock(),
        "delivery_agent": delivery_agent or MagicMock(),
    }
    context.args = args if args is not None else []
    return context


def _make_plan(
    tasks: list[str] | None = None,
    reminders: list[str] | None = None,
    tips: list[str] | None = None,
) -> DailyPlanOutput:
    return DailyPlanOutput(
        tasks=tasks or ["Finish the report"],
        reminders=reminders or ["Stand-up at 10am"],
        tips=tips or ["Take regular breaks"],
    )


def _make_orchestrator(plan: DailyPlanOutput | None = None) -> MagicMock:
    """Return a mock Orchestrator with AsyncMock methods."""
    orch = MagicMock()
    orch.get_daily_plan = AsyncMock(return_value=plan or _make_plan())
    orch.ingest_document = AsyncMock(
        return_value={"task_count": 3, "file_path": "/tmp/test.txt"}
    )
    return orch


def _make_delivery_agent(formatted: str = "*Tasks*\n• Finish the report") -> MagicMock:
    """Return a mock DeliveryAgent."""
    agent = MagicMock()
    agent.format_daily_plan = MagicMock(return_value=formatted)
    return agent


# ---------------------------------------------------------------------------
# 11.2 — /start handler
# ---------------------------------------------------------------------------


class TestCmdStart:
    @pytest.mark.asyncio
    async def test_start_calls_reply_text(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        update.message.reply_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_reply_contains_welcome(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "Welcome" in text or "welcome" in text.lower()

    @pytest.mark.asyncio
    async def test_start_reply_lists_plan_command(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/plan" in text

    @pytest.mark.asyncio
    async def test_start_reply_lists_focus_command(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/focus" in text

    @pytest.mark.asyncio
    async def test_start_reply_lists_review_command(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/review" in text

    @pytest.mark.asyncio
    async def test_start_reply_lists_ingest_command(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/ingest" in text

    @pytest.mark.asyncio
    async def test_start_reply_lists_start_command(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/start" in text

    @pytest.mark.asyncio
    async def test_start_uses_markdown_parse_mode(self) -> None:
        update = _make_update()
        context = _make_context()

        await cmd_start(update, context)

        kwargs = update.message.reply_text.call_args[1]
        assert kwargs.get("parse_mode") == "Markdown"


# ---------------------------------------------------------------------------
# 11.3 — /plan handler
# ---------------------------------------------------------------------------


class TestCmdPlan:
    @pytest.mark.asyncio
    async def test_plan_calls_get_daily_plan_with_plan_mode(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, delivery_agent=_make_delivery_agent())
        update = _make_update()

        await cmd_plan(update, context)

        orch.get_daily_plan.assert_called_once_with(WorkingMode.PLAN)

    @pytest.mark.asyncio
    async def test_plan_calls_format_daily_plan(self) -> None:
        plan = _make_plan()
        orch = _make_orchestrator(plan=plan)
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_plan(update, context)

        delivery.format_daily_plan.assert_called_once_with(plan)

    @pytest.mark.asyncio
    async def test_plan_sends_formatted_text(self) -> None:
        formatted = "*Tasks*\n• My task"
        orch = _make_orchestrator()
        delivery = _make_delivery_agent(formatted=formatted)
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_plan(update, context)

        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert text == formatted

    @pytest.mark.asyncio
    async def test_plan_uses_markdown_parse_mode(self) -> None:
        orch = _make_orchestrator()
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_plan(update, context)

        kwargs = update.message.reply_text.call_args[1]
        assert kwargs.get("parse_mode") == "Markdown"


# ---------------------------------------------------------------------------
# 11.3 — /focus handler
# ---------------------------------------------------------------------------


class TestCmdFocus:
    @pytest.mark.asyncio
    async def test_focus_calls_get_daily_plan_with_focus_mode(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, delivery_agent=_make_delivery_agent())
        update = _make_update()

        await cmd_focus(update, context)

        orch.get_daily_plan.assert_called_once_with(WorkingMode.FOCUS)

    @pytest.mark.asyncio
    async def test_focus_calls_format_daily_plan(self) -> None:
        plan = _make_plan()
        orch = _make_orchestrator(plan=plan)
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_focus(update, context)

        delivery.format_daily_plan.assert_called_once_with(plan)

    @pytest.mark.asyncio
    async def test_focus_sends_formatted_text(self) -> None:
        formatted = "*Tasks*\n• Focus task"
        orch = _make_orchestrator()
        delivery = _make_delivery_agent(formatted=formatted)
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_focus(update, context)

        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert text == formatted

    @pytest.mark.asyncio
    async def test_focus_uses_markdown_parse_mode(self) -> None:
        orch = _make_orchestrator()
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_focus(update, context)

        kwargs = update.message.reply_text.call_args[1]
        assert kwargs.get("parse_mode") == "Markdown"


# ---------------------------------------------------------------------------
# 11.3 — /review handler
# ---------------------------------------------------------------------------


class TestCmdReview:
    @pytest.mark.asyncio
    async def test_review_calls_get_daily_plan_with_review_mode(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, delivery_agent=_make_delivery_agent())
        update = _make_update()

        await cmd_review(update, context)

        orch.get_daily_plan.assert_called_once_with(WorkingMode.REVIEW)

    @pytest.mark.asyncio
    async def test_review_calls_format_daily_plan(self) -> None:
        plan = _make_plan()
        orch = _make_orchestrator(plan=plan)
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_review(update, context)

        delivery.format_daily_plan.assert_called_once_with(plan)

    @pytest.mark.asyncio
    async def test_review_sends_formatted_text(self) -> None:
        formatted = "*Tasks*\n• Review task"
        orch = _make_orchestrator()
        delivery = _make_delivery_agent(formatted=formatted)
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_review(update, context)

        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert text == formatted

    @pytest.mark.asyncio
    async def test_review_uses_markdown_parse_mode(self) -> None:
        orch = _make_orchestrator()
        delivery = _make_delivery_agent()
        context = _make_context(orchestrator=orch, delivery_agent=delivery)
        update = _make_update()

        await cmd_review(update, context)

        kwargs = update.message.reply_text.call_args[1]
        assert kwargs.get("parse_mode") == "Markdown"


# ---------------------------------------------------------------------------
# 11.4 — /ingest handler
# ---------------------------------------------------------------------------


class TestCmdIngest:
    @pytest.mark.asyncio
    async def test_ingest_with_file_path_calls_ingest_document(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/test.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        orch.ingest_document.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_passes_correct_file_path(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/test.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        call_args = orch.ingest_document.call_args[0]
        assert call_args[0] == "/tmp/test.txt"

    @pytest.mark.asyncio
    async def test_ingest_detects_txt_file_type(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/notes.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        call_args = orch.ingest_document.call_args[0]
        assert call_args[1] == ".txt"

    @pytest.mark.asyncio
    async def test_ingest_detects_pdf_file_type(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/report.pdf"])
        update = _make_update()

        await cmd_ingest(update, context)

        call_args = orch.ingest_document.call_args[0]
        assert call_args[1] == ".pdf"

    @pytest.mark.asyncio
    async def test_ingest_detects_md_file_type(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/notes.md"])
        update = _make_update()

        await cmd_ingest(update, context)

        call_args = orch.ingest_document.call_args[0]
        assert call_args[1] == ".md"

    @pytest.mark.asyncio
    async def test_ingest_defaults_to_txt_for_unknown_extension(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/file.xyz"])
        update = _make_update()

        await cmd_ingest(update, context)

        call_args = orch.ingest_document.call_args[0]
        assert call_args[1] == ".txt"

    @pytest.mark.asyncio
    async def test_ingest_sends_confirmation_message(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/test.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        update.message.reply_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_confirmation_contains_task_count(self) -> None:
        orch = _make_orchestrator()
        orch.ingest_document = AsyncMock(
            return_value={"task_count": 5, "file_path": "/tmp/test.txt"}
        )
        context = _make_context(orchestrator=orch, args=["/tmp/test.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "5" in text

    @pytest.mark.asyncio
    async def test_ingest_confirmation_contains_file_path(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=["/tmp/test.txt"])
        update = _make_update()

        await cmd_ingest(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/tmp/test.txt" in text

    @pytest.mark.asyncio
    async def test_ingest_without_args_sends_usage_instructions(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=[])
        update = _make_update()

        await cmd_ingest(update, context)

        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert "Usage" in text or "usage" in text.lower()

    @pytest.mark.asyncio
    async def test_ingest_without_args_does_not_call_orchestrator(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=[])
        update = _make_update()

        await cmd_ingest(update, context)

        orch.ingest_document.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingest_without_args_mentions_ingest_command(self) -> None:
        orch = _make_orchestrator()
        context = _make_context(orchestrator=orch, args=[])
        update = _make_update()

        await cmd_ingest(update, context)

        text = update.message.reply_text.call_args[0][0]
        assert "/ingest" in text


# ---------------------------------------------------------------------------
# _detect_file_type helper
# ---------------------------------------------------------------------------


class TestDetectFileType:
    def test_txt_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.txt") == ".txt"

    def test_md_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.md") == ".md"

    def test_pdf_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.pdf") == ".pdf"

    def test_png_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.png") == ".png"

    def test_jpg_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.jpg") == ".jpg"

    def test_jpeg_extension_detected(self) -> None:
        assert _detect_file_type("/path/to/file.jpeg") == ".jpeg"

    def test_unknown_extension_defaults_to_txt(self) -> None:
        assert _detect_file_type("/path/to/file.xyz") == ".txt"

    def test_no_extension_defaults_to_txt(self) -> None:
        assert _detect_file_type("/path/to/file") == ".txt"

    def test_uppercase_extension_normalized(self) -> None:
        assert _detect_file_type("/path/to/file.PDF") == ".pdf"

    def test_mixed_case_extension_normalized(self) -> None:
        assert _detect_file_type("/path/to/file.Txt") == ".txt"
