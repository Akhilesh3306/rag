"""
Unit and property-based tests for agents/delivery_agent.py

Uses AsyncMock for telegram.Bot so no live API calls are made.

Validates:
- format_daily_plan produces Telegram Markdown output with correct headers
- _split_message splits correctly at 4096 characters
- Telegram API error is caught, logged, and returned as structured AgentError
- Property 6: for any text input, _split_message produces segments all ≤ 4096 chars
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from telegram.error import TelegramError

from agents.delivery_agent import AgentError, DeliveryAgent, DeliveryResult
from guardrails.models import DailyPlanOutput


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TELEGRAM_LIMIT = 4096


def _make_bot() -> MagicMock:
    """Return a mock telegram.Bot with an async send_message method."""
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock())
    return bot


def _make_plan(
    tasks: list[str] | None = None,
    reminders: list[str] | None = None,
    tips: list[str] | None = None,
) -> DailyPlanOutput:
    return DailyPlanOutput(
        tasks=tasks or ["Finish the report", "Review pull requests"],
        reminders=reminders or ["Stand-up at 10am"],
        tips=tips or ["Take regular breaks to stay focused"],
    )


# ---------------------------------------------------------------------------
# 8.2 — format_daily_plan produces Markdown output
# ---------------------------------------------------------------------------


class TestFormatDailyPlan:
    def test_output_contains_tasks_header(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan()

        result = agent.format_daily_plan(plan)

        assert "*Tasks*" in result

    def test_output_contains_reminders_header(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan()

        result = agent.format_daily_plan(plan)

        assert "*Reminders*" in result

    def test_output_contains_tips_header(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan()

        result = agent.format_daily_plan(plan)

        assert "*Tips*" in result

    def test_output_contains_all_task_items(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan(tasks=["Task Alpha", "Task Beta"])

        result = agent.format_daily_plan(plan)

        assert "Task Alpha" in result
        assert "Task Beta" in result

    def test_output_contains_all_reminder_items(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan(reminders=["Reminder one", "Reminder two"])

        result = agent.format_daily_plan(plan)

        assert "Reminder one" in result
        assert "Reminder two" in result

    def test_output_contains_all_tip_items(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan(tips=["Tip A", "Tip B"])

        result = agent.format_daily_plan(plan)

        assert "Tip A" in result
        assert "Tip B" in result

    def test_output_is_string(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan()

        result = agent.format_daily_plan(plan)

        assert isinstance(result, str)

    def test_sections_appear_in_correct_order(self) -> None:
        """Tasks section should appear before Reminders, which appears before Tips."""
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan()

        result = agent.format_daily_plan(plan)

        tasks_pos = result.index("*Tasks*")
        reminders_pos = result.index("*Reminders*")
        tips_pos = result.index("*Tips*")

        assert tasks_pos < reminders_pos < tips_pos

    def test_single_item_plan(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        plan = _make_plan(tasks=["Only task"], reminders=["Only reminder"], tips=["Only tip"])

        result = agent.format_daily_plan(plan)

        assert "*Tasks*" in result
        assert "*Reminders*" in result
        assert "*Tips*" in result
        assert "Only task" in result
        assert "Only reminder" in result
        assert "Only tip" in result


# ---------------------------------------------------------------------------
# 8.3 — _split_message splits correctly at 4096
# ---------------------------------------------------------------------------


class TestSplitMessage:
    def test_short_text_returns_single_segment(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "Hello, world!"

        result = agent._split_message(text)

        assert result == ["Hello, world!"]

    def test_text_exactly_at_limit_returns_single_segment(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * _TELEGRAM_LIMIT

        result = agent._split_message(text)

        assert len(result) == 1
        assert result[0] == text

    def test_text_one_over_limit_returns_two_segments(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * (_TELEGRAM_LIMIT + 1)

        result = agent._split_message(text)

        assert len(result) == 2

    def test_5000_char_text_returns_two_segments(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * 5000

        result = agent._split_message(text)

        assert len(result) == 2

    def test_5000_char_text_each_segment_within_limit(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * 5000

        result = agent._split_message(text)

        for segment in result:
            assert len(segment) <= _TELEGRAM_LIMIT

    def test_5000_char_text_segments_cover_full_text(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * 5000

        result = agent._split_message(text)

        assert "".join(result) == text

    def test_large_text_all_segments_within_limit(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "x" * 20000

        result = agent._split_message(text)

        for segment in result:
            assert len(segment) <= _TELEGRAM_LIMIT

    def test_large_text_segments_reconstruct_original(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "x" * 20000

        result = agent._split_message(text)

        assert "".join(result) == text

    def test_empty_string_returns_single_empty_segment(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())

        result = agent._split_message("")

        assert result == [""]

    def test_custom_limit_is_respected(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "a" * 100

        result = agent._split_message(text, limit=30)

        for segment in result:
            assert len(segment) <= 30

    def test_custom_limit_segments_reconstruct_original(self) -> None:
        agent = DeliveryAgent(bot=_make_bot())
        text = "abcdefghij" * 10  # 100 chars

        result = agent._split_message(text, limit=30)

        assert "".join(result) == text


# ---------------------------------------------------------------------------
# 8.4 — Telegram API error is logged and returned as structured AgentError
# ---------------------------------------------------------------------------


class TestSendMessage:
    @pytest.mark.asyncio
    async def test_successful_send_returns_delivery_result(self) -> None:
        bot = _make_bot()
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="12345")

        assert isinstance(result, DeliveryResult)
        assert result.success is True
        assert result.chat_id == "12345"

    @pytest.mark.asyncio
    async def test_successful_send_message_count_matches_segments(self) -> None:
        bot = _make_bot()
        agent = DeliveryAgent(bot=bot)
        # Short text → 1 segment
        result = await agent.send_message("Short message", chat_id="12345")

        assert isinstance(result, DeliveryResult)
        assert result.message_count == 1

    @pytest.mark.asyncio
    async def test_long_text_sends_multiple_segments(self) -> None:
        bot = _make_bot()
        agent = DeliveryAgent(bot=bot)
        text = "a" * 5000  # 2 segments

        result = await agent.send_message(text, chat_id="12345")

        assert isinstance(result, DeliveryResult)
        assert result.message_count == 2
        assert bot.send_message.call_count == 2

    @pytest.mark.asyncio
    async def test_telegram_error_returns_agent_error(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Network error"))
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="12345")

        assert isinstance(result, AgentError)

    @pytest.mark.asyncio
    async def test_telegram_error_has_correct_error_type(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Network error"))
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="12345")

        assert isinstance(result, AgentError)
        assert result.error_type == "TelegramDeliveryError"

    @pytest.mark.asyncio
    async def test_telegram_error_has_correct_component(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Network error"))
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="12345")

        assert isinstance(result, AgentError)
        assert result.component == "Delivery_Agent"

    @pytest.mark.asyncio
    async def test_telegram_error_is_logged_at_error_level(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Connection refused"))
        agent = DeliveryAgent(bot=bot)

        with patch("agents.delivery_agent.logger") as mock_logger:
            result = await agent.send_message("Hello!", chat_id="12345")

        mock_logger.error.assert_called_once()
        assert isinstance(result, AgentError)

    @pytest.mark.asyncio
    async def test_telegram_error_detail_contains_chat_id(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Timeout"))
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="99999")

        assert isinstance(result, AgentError)
        assert result.detail["chat_id"] == "99999"

    @pytest.mark.asyncio
    async def test_telegram_error_detail_contains_error_message(self) -> None:
        bot = MagicMock()
        bot.send_message = AsyncMock(side_effect=TelegramError("Bad Gateway"))
        agent = DeliveryAgent(bot=bot)

        result = await agent.send_message("Hello!", chat_id="12345")

        assert isinstance(result, AgentError)
        assert "Bad Gateway" in result.detail["error"]

    @pytest.mark.asyncio
    async def test_send_message_uses_markdown_parse_mode(self) -> None:
        bot = _make_bot()
        agent = DeliveryAgent(bot=bot)

        await agent.send_message("*Bold text*", chat_id="12345")

        call_kwargs = bot.send_message.call_args.kwargs
        assert call_kwargs.get("parse_mode") == "Markdown"

    @pytest.mark.asyncio
    async def test_send_message_passes_correct_chat_id(self) -> None:
        bot = _make_bot()
        agent = DeliveryAgent(bot=bot)

        await agent.send_message("Hello!", chat_id="777")

        call_kwargs = bot.send_message.call_args.kwargs
        assert call_kwargs.get("chat_id") == "777"


# ---------------------------------------------------------------------------
# Property 6: for any text input, _split_message produces segments all ≤ 4096
# Validates: Requirements 8.4, 8.5
# ---------------------------------------------------------------------------


@given(st.text(min_size=1, max_size=50_000))
@settings(max_examples=100)
def test_message_split_length_invariant(text: str) -> None:
    """**Validates: Requirements 8.4, 8.5**

    Property 6: for any text input, _split_message produces segments all ≤ 4,096 characters.
    Feature: productivity-mcp, Property 6
    """
    agent = DeliveryAgent(bot=_make_bot())

    segments = agent._split_message(text)

    # Every segment must be within the Telegram limit
    for segment in segments:
        assert len(segment) <= _TELEGRAM_LIMIT

    # Segments must be non-empty list
    assert len(segments) >= 1

    # Concatenating all segments must reconstruct the original text
    assert "".join(segments) == text
