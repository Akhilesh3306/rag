"""
tests/conftest.py — shared pytest fixtures for the productivity-mcp test suite.

Provides:
- db_conn:        in-memory SQLite connection initialized from db/schema.sql
- task_agent:     TaskAgent backed by the in-memory connection
- tmp_chroma_dir: temporary directory path for ChromaDB (uses tmp_path)
- chroma_client:  ephemeral (in-memory) ChromaDB client — no disk I/O
- retrieval_agent: RetrievalAgent using the ephemeral ChromaDB client
- mock_anthropic_client: AsyncMock Anthropic client returning valid DailyPlanOutput JSON
- mock_telegram_bot:     MagicMock telegram.Bot with AsyncMock send_message
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import chromadb
import pytest

from agents.delivery_agent import DeliveryAgent
from agents.document_agent import DocumentAgent
from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.task_agent import TaskAgent

# ---------------------------------------------------------------------------
# Schema path
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_conn() -> sqlite3.Connection:
    """In-memory SQLite connection with the full schema applied.

    Each test that uses this fixture gets a fresh, isolated database.
    The schema is read from db/schema.sql so the fixture stays in sync
    with any schema changes automatically.
    """
    conn = sqlite3.connect(":memory:")
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.commit()
    return conn


@pytest.fixture()
def task_agent(db_conn: sqlite3.Connection) -> TaskAgent:
    """TaskAgent backed by the shared in-memory SQLite connection."""
    return TaskAgent(db_path=":memory:", conn=db_conn)


# ---------------------------------------------------------------------------
# ChromaDB fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_chroma_dir(tmp_path: Path) -> Path:
    """Temporary directory for a persistent ChromaDB instance.

    Uses pytest's built-in ``tmp_path`` fixture so the directory is
    automatically cleaned up after each test.
    """
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir()
    return chroma_dir


@pytest.fixture()
def chroma_client() -> chromadb.ClientAPI:
    """Ephemeral (in-memory) ChromaDB client — no disk I/O.

    Preferred over ``tmp_chroma_dir`` for unit tests because it is faster
    and avoids any filesystem interaction.
    """
    return chromadb.EphemeralClient()


@pytest.fixture()
def retrieval_agent(chroma_client: chromadb.ClientAPI) -> RetrievalAgent:
    """RetrievalAgent using the ephemeral ChromaDB client.

    A unique collection name is generated per test to prevent cross-test
    pollution when multiple tests share the same ephemeral client.
    """
    collection_name = f"tasks_{uuid.uuid4().hex[:8]}"
    return RetrievalAgent(client=chroma_client, collection_name=collection_name)


# ---------------------------------------------------------------------------
# Mock agent fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_anthropic_client() -> MagicMock:
    """Mock AsyncAnthropic client that returns a valid DailyPlanOutput JSON.

    The mock is pre-configured with a realistic response so tests that
    exercise the PlannerAgent do not need to set up their own mock.
    """
    valid_response = json.dumps(
        {
            "tasks": ["Review pull requests", "Write unit tests", "Update documentation"],
            "reminders": ["Stand-up at 10am", "1:1 with manager at 3pm"],
            "tips": ["Take a 5-minute break every hour to maintain focus."],
        }
    )
    mock_content = MagicMock()
    mock_content.text = valid_response

    mock_response = MagicMock()
    mock_response.content = [mock_content]

    mock_messages = MagicMock()
    mock_messages.create = AsyncMock(return_value=mock_response)

    mock_client = MagicMock()
    mock_client.messages = mock_messages
    return mock_client


@pytest.fixture()
def planner_agent(mock_anthropic_client: MagicMock) -> PlannerAgent:
    """PlannerAgent using the mocked Anthropic client."""
    return PlannerAgent(client=mock_anthropic_client)


@pytest.fixture()
def mock_telegram_bot() -> MagicMock:
    """Mock telegram.Bot whose send_message is an AsyncMock.

    Returns a MagicMock that mimics the interface used by DeliveryAgent
    without making any real network calls.
    """
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
    return bot


@pytest.fixture()
def delivery_agent(mock_telegram_bot: MagicMock) -> DeliveryAgent:
    """DeliveryAgent using the mocked Telegram bot."""
    return DeliveryAgent(bot=mock_telegram_bot)


@pytest.fixture()
def document_agent(task_agent: TaskAgent) -> DocumentAgent:
    """DocumentAgent backed by the in-memory TaskAgent."""
    return DocumentAgent(task_agent=task_agent)
