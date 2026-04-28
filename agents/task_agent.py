"""
Task Agent — all SQLite CRUD operations for the productivity-mcp system.

Provides:
- Task insert / update / retrieve / delete
- Interaction logging and retrieval
- Document record logging

All queries use parameterized statements to prevent SQL injection.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"


@dataclass
class Task:
    id: str
    description: str
    status: TaskStatus
    created_at: datetime
    updated_at: Optional[datetime] = None


@dataclass
class InteractionRecord:
    id: str
    tool_name: str
    input_summary: str
    outcome: str  # "success" | "failure"
    created_at: datetime


@dataclass
class DocumentRecord:
    id: str
    file_path: str
    file_type: str
    char_count: int
    ingested_at: datetime


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class TaskNotFoundError(Exception):
    """Raised when a task ID does not exist in the database."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(f"Task not found: {task_id!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    """Return an ISO-8601 UTC string from a datetime."""
    return dt.isoformat()


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 string back to a datetime, or return None."""
    if value is None:
        return None
    # Python 3.11+ fromisoformat handles the trailing 'Z' and '+00:00'.
    # For 3.10 compatibility we normalise the string first.
    value = value.replace("Z", "+00:00")
    return datetime.fromisoformat(value)


def _row_to_task(row: tuple) -> Task:
    """Convert a DB row (id, description, status, created_at, updated_at) → Task."""
    task_id, description, status, created_at, updated_at = row
    return Task(
        id=task_id,
        description=description,
        status=TaskStatus(status),
        created_at=_parse_dt(created_at),  # type: ignore[arg-type]
        updated_at=_parse_dt(updated_at),
    )


def _row_to_interaction(row: tuple) -> InteractionRecord:
    """Convert a DB row → InteractionRecord."""
    rec_id, tool_name, input_summary, outcome, created_at = row
    return InteractionRecord(
        id=rec_id,
        tool_name=tool_name,
        input_summary=input_summary,
        outcome=outcome,
        created_at=_parse_dt(created_at),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# TaskAgent
# ---------------------------------------------------------------------------

class TaskAgent:
    """Manages all SQLite persistence for tasks, interactions, and documents.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Use ``":memory:"`` for tests.
    conn:
        Optional pre-existing ``sqlite3.Connection``.  When supplied the
        agent uses it directly (useful for in-memory test databases that
        must share a single connection).
    """

    def __init__(
        self,
        db_path: str = "./productivity.db",
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        self._db_path = db_path
        self._conn = conn  # shared connection (tests / in-memory)

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        """Return the shared connection or open a new one."""
        if self._conn is not None:
            return self._conn
        return sqlite3.connect(self._db_path)

    def _close(self, conn: sqlite3.Connection) -> None:
        """Close the connection only if it is not the shared one."""
        if conn is not self._conn:
            conn.close()

    # ------------------------------------------------------------------
    # Task CRUD
    # ------------------------------------------------------------------

    def insert_task(self, description: str) -> Task:
        """Insert a new task with status ``pending`` and return it.

        Parameters
        ----------
        description:
            Human-readable task description (non-empty).

        Returns
        -------
        Task
            The newly created task with a generated UUID and timestamps.
        """
        task_id = str(uuid.uuid4())
        now = _utc_now()
        sql = (
            "INSERT INTO tasks (id, description, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)"
        )
        conn = self._get_conn()
        try:
            conn.execute(sql, (task_id, description, TaskStatus.PENDING.value, _iso(now), None))
            conn.commit()
        finally:
            self._close(conn)

        return Task(
            id=task_id,
            description=description,
            status=TaskStatus.PENDING,
            created_at=now,
            updated_at=None,
        )

    def update_task_status(self, task_id: str, status: TaskStatus) -> Task:
        """Update the status of an existing task.

        Parameters
        ----------
        task_id:
            UUID of the task to update.
        status:
            New ``TaskStatus`` value.

        Returns
        -------
        Task
            The updated task.

        Raises
        ------
        TaskNotFoundError
            If no task with *task_id* exists.
        """
        now = _utc_now()
        sql_update = (
            "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?"
        )
        sql_select = (
            "SELECT id, description, status, created_at, updated_at FROM tasks WHERE id = ?"
        )
        conn = self._get_conn()
        try:
            cursor = conn.execute(sql_update, (status.value, _iso(now), task_id))
            conn.commit()
            if cursor.rowcount == 0:
                raise TaskNotFoundError(task_id)
            row = conn.execute(sql_select, (task_id,)).fetchone()
        finally:
            self._close(conn)

        return _row_to_task(row)

    def get_tasks(self, status: Optional[TaskStatus] = None) -> list[Task]:
        """Retrieve tasks, optionally filtered by status.

        Parameters
        ----------
        status:
            When provided, only tasks with this status are returned.
            When ``None``, all tasks are returned.

        Returns
        -------
        list[Task]
            Tasks ordered by ``created_at`` ascending.
        """
        if status is not None:
            sql = (
                "SELECT id, description, status, created_at, updated_at "
                "FROM tasks WHERE status = ? ORDER BY created_at ASC"
            )
            params: tuple = (status.value,)
        else:
            sql = (
                "SELECT id, description, status, created_at, updated_at "
                "FROM tasks ORDER BY created_at ASC"
            )
            params = ()

        conn = self._get_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            self._close(conn)

        return [_row_to_task(row) for row in rows]

    def delete_task(self, task_id: str) -> bool:
        """Delete a task by ID.

        Parameters
        ----------
        task_id:
            UUID of the task to delete.

        Returns
        -------
        bool
            ``True`` on successful deletion.

        Raises
        ------
        TaskNotFoundError
            If no task with *task_id* exists.
        """
        sql = "DELETE FROM tasks WHERE id = ?"
        conn = self._get_conn()
        try:
            cursor = conn.execute(sql, (task_id,))
            conn.commit()
            if cursor.rowcount == 0:
                raise TaskNotFoundError(task_id)
        finally:
            self._close(conn)

        return True

    # ------------------------------------------------------------------
    # Interaction logging
    # ------------------------------------------------------------------

    def log_interaction(self, record: InteractionRecord) -> None:
        """Persist an interaction record to the database.

        Parameters
        ----------
        record:
            The ``InteractionRecord`` to store.  ``input_summary`` is
            automatically truncated to 500 characters.
        """
        sql = (
            "INSERT INTO interactions (id, tool_name, input_summary, outcome, created_at) "
            "VALUES (?, ?, ?, ?, ?)"
        )
        # Enforce 500-char truncation on input_summary
        summary = record.input_summary[:500]
        conn = self._get_conn()
        try:
            conn.execute(
                sql,
                (record.id, record.tool_name, summary, record.outcome, _iso(record.created_at)),
            )
            conn.commit()
        finally:
            self._close(conn)

    def get_interactions(self, limit: int = 50) -> list[InteractionRecord]:
        """Retrieve interaction records ordered by ``created_at`` descending.

        Parameters
        ----------
        limit:
            Maximum number of records to return (default 50).

        Returns
        -------
        list[InteractionRecord]
            Most-recent interactions first.
        """
        sql = (
            "SELECT id, tool_name, input_summary, outcome, created_at "
            "FROM interactions ORDER BY created_at DESC LIMIT ?"
        )
        conn = self._get_conn()
        try:
            rows = conn.execute(sql, (limit,)).fetchall()
        finally:
            self._close(conn)

        return [_row_to_interaction(row) for row in rows]

    # ------------------------------------------------------------------
    # Document logging
    # ------------------------------------------------------------------

    def log_document(self, record: DocumentRecord) -> None:
        """Persist a document record to the database.

        Parameters
        ----------
        record:
            The ``DocumentRecord`` to store.
        """
        sql = (
            "INSERT INTO documents (id, file_path, file_type, char_count, ingested_at) "
            "VALUES (?, ?, ?, ?, ?)"
        )
        conn = self._get_conn()
        try:
            conn.execute(
                sql,
                (
                    record.id,
                    record.file_path,
                    record.file_type,
                    record.char_count,
                    _iso(record.ingested_at),
                ),
            )
            conn.commit()
        finally:
            self._close(conn)
