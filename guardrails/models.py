"""
Guardrails — input and output validation models.

All MCP tool inputs are validated through Pydantic v2 models defined here.
String fields are validated to:
  - be non-empty after stripping whitespace
  - not exceed MAX_STRING_LENGTH characters
  - not contain any keyword from BLOCKLIST (case-insensitive)

Output models enforce schema completeness for LLM-generated responses.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, field_validator, model_validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_STRING_LENGTH = 10_000

BLOCKLIST: list[str] = [
    "DROP TABLE",
    "DELETE FROM",
    "<script>",
    "javascript:",
    "eval(",
]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class WorkingMode(str, Enum):
    FOCUS = "focus"
    PLAN = "plan"
    REVIEW = "review"


# ---------------------------------------------------------------------------
# Shared validator helpers
# ---------------------------------------------------------------------------


def _validate_string_field(value: str, field_name: str = "field") -> str:
    """
    Validate a string field:
    1. Reject empty / whitespace-only strings.
    2. Reject strings longer than MAX_STRING_LENGTH.
    3. Reject strings containing any BLOCKLIST keyword (case-insensitive).

    Returns the original (un-stripped) value on success so callers receive
    exactly what was submitted.
    """
    if not value.strip():
        raise ValueError(
            f"Field '{field_name}' must not be empty or whitespace-only."
        )
    if len(value) > MAX_STRING_LENGTH:
        raise ValueError(
            f"Field '{field_name}' exceeds the maximum allowed length of "
            f"{MAX_STRING_LENGTH} characters (got {len(value)})."
        )
    lower = value.lower()
    for keyword in BLOCKLIST:
        if keyword.lower() in lower:
            raise ValueError(
                f"Field '{field_name}' contains a blocked keyword: {keyword!r}."
            )
    return value


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------


class IngestDocumentInput(BaseModel):
    """Input model for the ingest_document MCP tool."""

    file_path: str
    file_type: Literal[".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"]

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, v: str) -> str:
        return _validate_string_field(v, "file_path")


class GetDailyPlanInput(BaseModel):
    """Input model for the get_daily_plan MCP tool."""

    mode: WorkingMode


class SearchTasksInput(BaseModel):
    """Input model for the search_tasks MCP tool."""

    query: str
    top_k: int = 5

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        return _validate_string_field(v, "query")


class SendReminderInput(BaseModel):
    """Input model for the send_reminder MCP tool."""

    task_id: str
    message: str

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, v: str) -> str:
        return _validate_string_field(v, "task_id")

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        return _validate_string_field(v, "message")


class LogInteractionInput(BaseModel):
    """Input model for the log_interaction MCP tool."""

    user_id: str
    action: str

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        return _validate_string_field(v, "user_id")

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        return _validate_string_field(v, "action")


# ---------------------------------------------------------------------------
# Output models
# ---------------------------------------------------------------------------


class DailyPlanOutput(BaseModel):
    """Validated output from the Planner Agent / Claude API."""

    tasks: list[str]
    reminders: list[str]
    tips: list[str]

    @field_validator("tasks", "reminders", "tips")
    @classmethod
    def validate_non_empty_list(cls, v: list[str]) -> list[str]:
        if len(v) < 1:
            raise ValueError("List must contain at least one item.")
        return v


# ---------------------------------------------------------------------------
# Error models
# ---------------------------------------------------------------------------


class ValidationError(BaseModel):
    """Structured error returned when input validation fails."""

    field: str
    rejected_value_length: int | None
    matched_keyword: str | None
    reason: str


class OutputValidationError(BaseModel):
    """Structured error returned when LLM output fails schema validation."""

    schema_field: str
    received_value: Any
