"""
Unit tests for agents/task_agent.py

Uses an in-memory SQLite database initialised from db/schema.sql so that
every test starts with a clean, schema-correct database without touching
the filesystem.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agents.task_agent import (
    DocumentRecord,
    InteractionRecord,
    TaskAgent,
    TaskNotFoundError,
    TaskStatus,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


@pytest.fixture()
def conn() -> sqlite3.Connection:
    """Return an in-memory SQLite connection with the schema applied."""
    c = sqlite3.connect(":memory:")
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    c.executescript(schema_sql)
    c.commit()
    return c


@pytest.fixture()
def agent(conn: sqlite3.Connection) -> TaskAgent:
    """Return a TaskAgent backed by the in-memory connection."""
    return TaskAgent(db_path=":memory:", conn=conn)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _make_interaction(tool: str = "test_tool", outcome: str = "success") -> InteractionRecord:
    return InteractionRecord(
        id=str(uuid.uuid4()),
        tool_name=tool,
        input_summary="some input",
        outcome=outcome,
        created_at=_utc_now(),
    )


# ---------------------------------------------------------------------------
# insert_task
# ---------------------------------------------------------------------------

class TestInsertTask:
    def test_returns_task_with_uuid(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Buy groceries")
        assert task.id  # non-empty
        # Should be a valid UUID
        uuid.UUID(task.id)

    def test_returns_task_with_correct_description(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Write unit tests")
        assert task.description == "Write unit tests"

    def test_default_status_is_pending(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Some task")
        assert task.status == TaskStatus.PENDING

    def test_created_at_is_set(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Another task")
        assert isinstance(task.created_at, datetime)

    def test_updated_at_is_none_on_insert(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Fresh task")
        assert task.updated_at is None

    def test_task_is_persisted(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Persisted task")
        tasks = agent.get_tasks()
        assert any(t.id == task.id for t in tasks)

    def test_multiple_inserts_produce_unique_ids(self, agent: TaskAgent) -> None:
        t1 = agent.insert_task("Task one")
        t2 = agent.insert_task("Task two")
        assert t1.id != t2.id


# ---------------------------------------------------------------------------
# update_task_status
# ---------------------------------------------------------------------------

class TestUpdateTaskStatus:
    def test_updates_status(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Update me")
        updated = agent.update_task_status(task.id, TaskStatus.IN_PROGRESS)
        assert updated.status == TaskStatus.IN_PROGRESS

    def test_sets_updated_at(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Timestamp task")
        updated = agent.update_task_status(task.id, TaskStatus.DONE)
        assert updated.updated_at is not None
        assert isinstance(updated.updated_at, datetime)

    def test_preserves_description(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Keep my description")
        updated = agent.update_task_status(task.id, TaskStatus.DONE)
        assert updated.description == "Keep my description"

    def test_raises_task_not_found_for_missing_id(self, agent: TaskAgent) -> None:
        with pytest.raises(TaskNotFoundError) as exc_info:
            agent.update_task_status("nonexistent-id", TaskStatus.DONE)
        assert "nonexistent-id" in str(exc_info.value)

    def test_update_to_done(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Finish me")
        updated = agent.update_task_status(task.id, TaskStatus.DONE)
        assert updated.status == TaskStatus.DONE


# ---------------------------------------------------------------------------
# get_tasks
# ---------------------------------------------------------------------------

class TestGetTasks:
    def test_returns_empty_list_when_no_tasks(self, agent: TaskAgent) -> None:
        assert agent.get_tasks() == []

    def test_returns_all_tasks_without_filter(self, agent: TaskAgent) -> None:
        agent.insert_task("Task A")
        agent.insert_task("Task B")
        tasks = agent.get_tasks()
        assert len(tasks) == 2

    def test_filters_by_status(self, agent: TaskAgent) -> None:
        t1 = agent.insert_task("Pending task")
        t2 = agent.insert_task("Done task")
        agent.update_task_status(t2.id, TaskStatus.DONE)

        pending = agent.get_tasks(status=TaskStatus.PENDING)
        assert len(pending) == 1
        assert pending[0].id == t1.id

        done = agent.get_tasks(status=TaskStatus.DONE)
        assert len(done) == 1
        assert done[0].id == t2.id

    def test_ordered_by_created_at_ascending(self, agent: TaskAgent) -> None:
        """Tasks must come back in insertion (created_at ASC) order."""
        descriptions = ["First", "Second", "Third"]
        inserted_ids = []
        for desc in descriptions:
            t = agent.insert_task(desc)
            inserted_ids.append(t.id)
            # Small sleep to ensure distinct timestamps
            time.sleep(0.01)

        tasks = agent.get_tasks()
        retrieved_ids = [t.id for t in tasks]
        assert retrieved_ids == inserted_ids

    def test_created_at_values_are_non_decreasing(self, agent: TaskAgent) -> None:
        for i in range(3):
            agent.insert_task(f"Task {i}")
            time.sleep(0.01)
        tasks = agent.get_tasks()
        timestamps = [t.created_at for t in tasks]
        assert timestamps == sorted(timestamps)


# ---------------------------------------------------------------------------
# delete_task
# ---------------------------------------------------------------------------

class TestDeleteTask:
    def test_deletes_existing_task(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Delete me")
        result = agent.delete_task(task.id)
        assert result is True

    def test_task_no_longer_retrievable_after_delete(self, agent: TaskAgent) -> None:
        task = agent.insert_task("Gone soon")
        agent.delete_task(task.id)
        tasks = agent.get_tasks()
        assert not any(t.id == task.id for t in tasks)

    def test_raises_task_not_found_for_missing_id(self, agent: TaskAgent) -> None:
        with pytest.raises(TaskNotFoundError) as exc_info:
            agent.delete_task("does-not-exist")
        assert "does-not-exist" in str(exc_info.value)

    def test_delete_does_not_affect_other_tasks(self, agent: TaskAgent) -> None:
        t1 = agent.insert_task("Keep me")
        t2 = agent.insert_task("Delete me")
        agent.delete_task(t2.id)
        tasks = agent.get_tasks()
        assert len(tasks) == 1
        assert tasks[0].id == t1.id


# ---------------------------------------------------------------------------
# log_interaction / get_interactions
# ---------------------------------------------------------------------------

class TestInteractions:
    def test_log_and_retrieve_interaction(self, agent: TaskAgent) -> None:
        record = _make_interaction()
        agent.log_interaction(record)
        interactions = agent.get_interactions()
        assert len(interactions) == 1
        assert interactions[0].id == record.id

    def test_get_interactions_default_limit_50(self, agent: TaskAgent) -> None:
        for i in range(60):
            agent.log_interaction(_make_interaction(tool=f"tool_{i}"))
        interactions = agent.get_interactions()
        assert len(interactions) == 50

    def test_get_interactions_custom_limit(self, agent: TaskAgent) -> None:
        for i in range(10):
            agent.log_interaction(_make_interaction(tool=f"tool_{i}"))
        interactions = agent.get_interactions(limit=3)
        assert len(interactions) == 3

    def test_get_interactions_ordered_descending(self, agent: TaskAgent) -> None:
        """Most-recent interaction should come first."""
        for i in range(5):
            agent.log_interaction(_make_interaction(tool=f"tool_{i}"))
            time.sleep(0.01)
        interactions = agent.get_interactions()
        timestamps = [r.created_at for r in interactions]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_input_summary_truncated_to_500_chars(self, agent: TaskAgent) -> None:
        long_summary = "x" * 600
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name="test",
            input_summary=long_summary,
            outcome="success",
            created_at=_utc_now(),
        )
        agent.log_interaction(record)
        interactions = agent.get_interactions()
        assert len(interactions[0].input_summary) == 500

    def test_interaction_fields_preserved(self, agent: TaskAgent) -> None:
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name="ingest_document",
            input_summary="file.txt",
            outcome="failure",
            created_at=_utc_now(),
        )
        agent.log_interaction(record)
        retrieved = agent.get_interactions()[0]
        assert retrieved.tool_name == "ingest_document"
        assert retrieved.outcome == "failure"


# ---------------------------------------------------------------------------
# log_document
# ---------------------------------------------------------------------------

class TestLogDocument:
    def test_log_document_persists_record(self, agent: TaskAgent, conn: sqlite3.Connection) -> None:
        record = DocumentRecord(
            id=str(uuid.uuid4()),
            file_path="/tmp/test.txt",
            file_type=".txt",
            char_count=1234,
            ingested_at=_utc_now(),
        )
        agent.log_document(record)
        row = conn.execute("SELECT id, file_path, file_type, char_count FROM documents").fetchone()
        assert row is not None
        assert row[0] == record.id
        assert row[1] == "/tmp/test.txt"
        assert row[2] == ".txt"
        assert row[3] == 1234


# ===========================================================================
# Property-based tests (hypothesis)
# ===========================================================================


# ---------------------------------------------------------------------------
# Property 7: for any non-empty task description, inserting it increases the
# task count by exactly one and the task is retrievable by its ID
# Validates: Requirements 3.1
# ---------------------------------------------------------------------------

from hypothesis import given, settings
from hypothesis import strategies as st


@given(st.text(min_size=1, max_size=500))
@settings(max_examples=100)
def test_task_insertion_count(description: str) -> None:
    """
    **Validates: Requirements 3.1**

    Feature: productivity-mcp, Property 7
    For any non-empty task description, inserting it into the Database via
    the Task_Agent SHALL increase the total task count by exactly one, and
    the new task SHALL be retrievable by its assigned identifier.
    """
    # Each hypothesis example gets a fresh in-memory database to avoid
    # cross-example contamination.
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    c = sqlite3.connect(":memory:")
    c.executescript(schema_sql)
    c.commit()
    fresh_agent = TaskAgent(db_path=":memory:", conn=c)

    count_before = len(fresh_agent.get_tasks())
    new_task = fresh_agent.insert_task(description)
    count_after = len(fresh_agent.get_tasks())

    # Count must increase by exactly one
    assert count_after == count_before + 1

    # The new task must be retrievable by its assigned ID
    all_tasks = fresh_agent.get_tasks()
    matching = [t for t in all_tasks if t.id == new_task.id]
    assert len(matching) == 1
    assert matching[0].description == description
