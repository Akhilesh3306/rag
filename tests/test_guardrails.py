"""
Unit and property-based tests for guardrails/models.py.

Unit tests cover:
  - Valid inputs pass validation
  - Empty string rejection
  - Oversized string rejection
  - Blocked keyword rejection
  - Invalid WorkingMode rejection
  - DailyPlanOutput with empty list rejection

Property-based tests (hypothesis) cover:
  - Property 1: strings with length > 10,000 are rejected
  - Property 2: strings containing a blocked keyword are rejected
  - Property 3: whitespace-only strings are rejected
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError as PydanticValidationError

from guardrails.models import (
    BLOCKLIST,
    MAX_STRING_LENGTH,
    DailyPlanOutput,
    GetDailyPlanInput,
    IngestDocumentInput,
    LogInteractionInput,
    OutputValidationError,
    SearchTasksInput,
    SendReminderInput,
    ValidationError,
    WorkingMode,
)


# ===========================================================================
# Unit tests — valid inputs
# ===========================================================================


class TestValidInputs:
    def test_ingest_document_input_valid(self) -> None:
        obj = IngestDocumentInput(file_path="/home/user/doc.txt", file_type=".txt")
        assert obj.file_path == "/home/user/doc.txt"
        assert obj.file_type == ".txt"

    def test_ingest_document_all_valid_file_types(self) -> None:
        for ft in (".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"):
            obj = IngestDocumentInput(file_path="file" + ft, file_type=ft)
            assert obj.file_type == ft

    def test_get_daily_plan_input_focus(self) -> None:
        obj = GetDailyPlanInput(mode="focus")
        assert obj.mode == WorkingMode.FOCUS

    def test_get_daily_plan_input_plan(self) -> None:
        obj = GetDailyPlanInput(mode="plan")
        assert obj.mode == WorkingMode.PLAN

    def test_get_daily_plan_input_review(self) -> None:
        obj = GetDailyPlanInput(mode="review")
        assert obj.mode == WorkingMode.REVIEW

    def test_search_tasks_input_valid(self) -> None:
        obj = SearchTasksInput(query="find my tasks", top_k=3)
        assert obj.query == "find my tasks"
        assert obj.top_k == 3

    def test_search_tasks_input_default_top_k(self) -> None:
        obj = SearchTasksInput(query="search query")
        assert obj.top_k == 5

    def test_send_reminder_input_valid(self) -> None:
        obj = SendReminderInput(task_id="abc-123", message="Don't forget!")
        assert obj.task_id == "abc-123"
        assert obj.message == "Don't forget!"

    def test_log_interaction_input_valid(self) -> None:
        obj = LogInteractionInput(user_id="user_42", action="viewed daily plan")
        assert obj.user_id == "user_42"
        assert obj.action == "viewed daily plan"

    def test_daily_plan_output_valid(self) -> None:
        obj = DailyPlanOutput(
            tasks=["Task 1", "Task 2"],
            reminders=["Reminder 1"],
            tips=["Tip 1"],
        )
        assert len(obj.tasks) == 2
        assert len(obj.reminders) == 1
        assert len(obj.tips) == 1

    def test_validation_error_model(self) -> None:
        err = ValidationError(
            field="query",
            rejected_value_length=15000,
            matched_keyword=None,
            reason="Exceeds max length",
        )
        assert err.field == "query"
        assert err.rejected_value_length == 15000

    def test_output_validation_error_model(self) -> None:
        err = OutputValidationError(schema_field="tasks", received_value=[])
        assert err.schema_field == "tasks"
        assert err.received_value == []


# ===========================================================================
# Unit tests — empty string rejection
# ===========================================================================


class TestEmptyStringRejection:
    def test_search_tasks_empty_query_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="")

    def test_search_tasks_whitespace_query_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="   ")

    def test_send_reminder_empty_task_id_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SendReminderInput(task_id="", message="Hello")

    def test_send_reminder_empty_message_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SendReminderInput(task_id="abc-123", message="")

    def test_log_interaction_empty_user_id_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            LogInteractionInput(user_id="", action="some action")

    def test_log_interaction_empty_action_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            LogInteractionInput(user_id="user_1", action="")

    def test_ingest_document_empty_file_path_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            IngestDocumentInput(file_path="", file_type=".txt")

    def test_search_tasks_tab_only_query_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="\t\t\t")

    def test_search_tasks_newline_only_query_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="\n\n")


# ===========================================================================
# Unit tests — oversized string rejection
# ===========================================================================


class TestOversizedStringRejection:
    def test_search_tasks_query_at_limit_accepted(self) -> None:
        # Exactly 10,000 chars should be accepted
        obj = SearchTasksInput(query="a" * MAX_STRING_LENGTH)
        assert len(obj.query) == MAX_STRING_LENGTH

    def test_search_tasks_query_over_limit_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="a" * (MAX_STRING_LENGTH + 1))

    def test_send_reminder_message_over_limit_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SendReminderInput(task_id="abc-123", message="x" * (MAX_STRING_LENGTH + 1))

    def test_log_interaction_action_over_limit_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            LogInteractionInput(user_id="user_1", action="z" * (MAX_STRING_LENGTH + 1))

    def test_ingest_document_file_path_over_limit_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            IngestDocumentInput(file_path="/" + "a" * MAX_STRING_LENGTH, file_type=".txt")


# ===========================================================================
# Unit tests — blocked keyword rejection
# ===========================================================================


class TestBlockedKeywordRejection:
    @pytest.mark.parametrize("keyword", BLOCKLIST)
    def test_search_tasks_blocked_keyword_rejected(self, keyword: str) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query=f"please {keyword} something")

    def test_blocked_keyword_case_insensitive(self) -> None:
        # "DROP TABLE" in lowercase should still be rejected
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="drop table users")

    def test_blocked_keyword_mixed_case_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SearchTasksInput(query="Drop Table users")

    def test_send_reminder_blocked_keyword_in_message_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            SendReminderInput(task_id="abc-123", message="<script>alert(1)</script>")

    def test_log_interaction_blocked_keyword_in_action_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            LogInteractionInput(user_id="user_1", action="eval(malicious_code())")

    def test_ingest_document_blocked_keyword_in_path_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            IngestDocumentInput(
                file_path="javascript:void(0)", file_type=".txt"
            )


# ===========================================================================
# Unit tests — invalid WorkingMode rejection
# ===========================================================================


class TestWorkingModeValidation:
    def test_invalid_mode_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            GetDailyPlanInput(mode="invalid_mode")

    def test_empty_mode_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            GetDailyPlanInput(mode="")

    def test_uppercase_mode_rejected(self) -> None:
        # WorkingMode enum values are lowercase; "FOCUS" is not a valid member
        with pytest.raises(PydanticValidationError):
            GetDailyPlanInput(mode="FOCUS")

    def test_numeric_mode_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            GetDailyPlanInput(mode="1")

    def test_all_valid_modes_accepted(self) -> None:
        for mode in ("focus", "plan", "review"):
            obj = GetDailyPlanInput(mode=mode)
            assert obj.mode.value == mode


# ===========================================================================
# Unit tests — DailyPlanOutput empty list rejection
# ===========================================================================


class TestDailyPlanOutputValidation:
    def test_empty_tasks_list_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            DailyPlanOutput(tasks=[], reminders=["r1"], tips=["t1"])

    def test_empty_reminders_list_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            DailyPlanOutput(tasks=["task1"], reminders=[], tips=["t1"])

    def test_empty_tips_list_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            DailyPlanOutput(tasks=["task1"], reminders=["r1"], tips=[])

    def test_all_lists_non_empty_accepted(self) -> None:
        obj = DailyPlanOutput(tasks=["t"], reminders=["r"], tips=["tip"])
        assert obj.tasks == ["t"]


# ===========================================================================
# Property-based tests (hypothesis)
# ===========================================================================


# ---------------------------------------------------------------------------
# Property 1: for all strings with length > 10,000, Guardrails rejects input
# Validates: Requirements 7.3
# ---------------------------------------------------------------------------

@given(
    st.text(min_size=1, max_size=500).map(
        lambda s: s + "a" * (MAX_STRING_LENGTH + 1 - len(s))
    )
)
@settings(max_examples=100)
def test_guardrails_reject_oversized_string(s: str) -> None:
    """
    **Validates: Requirements 7.3**

    Feature: productivity-mcp, Property 1
    For any string whose length exceeds 10,000 characters, the Guardrails
    SHALL reject the input and raise a ValidationError.
    """
    assert len(s) > MAX_STRING_LENGTH, "Precondition: string must exceed max length"
    with pytest.raises(PydanticValidationError):
        SearchTasksInput(query=s)


# ---------------------------------------------------------------------------
# Property 2: for all strings containing a blocked keyword, Guardrails rejects
# Validates: Requirements 7.4
# ---------------------------------------------------------------------------

@given(st.text(), st.sampled_from(BLOCKLIST))
@settings(max_examples=100)
def test_guardrails_reject_blocked_keyword(text: str, keyword: str) -> None:
    """
    **Validates: Requirements 7.4**

    Feature: productivity-mcp, Property 2
    For any string that contains at least one keyword from the configured
    blocklist, the Guardrails SHALL reject the input.
    """
    # Build a string that definitely contains the keyword and is within length
    combined = (text + keyword)[:MAX_STRING_LENGTH]
    # Ensure the keyword is still present after truncation
    if keyword.lower() not in combined.lower():
        combined = keyword  # fallback: just the keyword itself

    with pytest.raises(PydanticValidationError):
        SearchTasksInput(query=combined)


# ---------------------------------------------------------------------------
# Property 3: for all whitespace-only strings, Guardrails rejects input
# Validates: Requirements 7.2
# ---------------------------------------------------------------------------

@given(st.text(alphabet=" \t\n\r", min_size=1))
@settings(max_examples=100)
def test_guardrails_reject_whitespace_only(s: str) -> None:
    """
    **Validates: Requirements 7.2**

    Feature: productivity-mcp, Property 3
    For any string composed entirely of whitespace characters, the Guardrails
    SHALL reject the input.
    """
    with pytest.raises(PydanticValidationError):
        SearchTasksInput(query=s)


# ---------------------------------------------------------------------------
# Property 5: for any valid DailyPlanOutput instance, all three lists are
# non-empty
# Validates: Requirements 5.4, 8.2
# ---------------------------------------------------------------------------

@given(
    st.lists(st.text(min_size=1), min_size=1),
    st.lists(st.text(min_size=1), min_size=1),
    st.lists(st.text(min_size=1), min_size=1),
)
@settings(max_examples=100)
def test_daily_plan_output_completeness(
    tasks: list[str],
    reminders: list[str],
    tips: list[str],
) -> None:
    """
    **Validates: Requirements 5.4, 8.2**

    Feature: productivity-mcp, Property 5
    For any valid DailyPlanOutput instance (constructed with non-empty lists),
    the resulting object SHALL contain at least one task string, at least one
    reminder string, and at least one motivational tip string.
    """
    plan = DailyPlanOutput(tasks=tasks, reminders=reminders, tips=tips)

    assert len(plan.tasks) >= 1
    assert len(plan.reminders) >= 1
    assert len(plan.tips) >= 1
