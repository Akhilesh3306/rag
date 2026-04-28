"""
Unit and property-based tests for agents/retrieval_agent.py.

Uses chromadb.EphemeralClient() so no disk I/O occurs during testing.

Unit tests cover:
  - embed_and_upsert stores a vector and it is retrievable
  - search returns at most top_k results
  - search returns all results when collection size < top_k
  - re-embedding on update (upsert replaces the previous vector)

Property-based tests (hypothesis) cover:
  - Property 4: for any non-empty task description, embedding then storing
    then retrieving by the same description returns the original task as the
    top result.
"""

from __future__ import annotations

import uuid

import chromadb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agents.retrieval_agent import RetrievalAgent, SearchHit


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def agent() -> RetrievalAgent:
    """Return a RetrievalAgent backed by an ephemeral (in-memory) ChromaDB.

    Each fixture invocation uses a unique collection name so that tests are
    fully isolated even though EphemeralClient shares an in-memory store.
    """
    client = chromadb.EphemeralClient()
    # Use a unique collection name per test to avoid cross-test contamination
    collection_name = f"tasks_{uuid.uuid4().hex}"
    return RetrievalAgent(client=client, collection_name=collection_name)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Unit tests — embed_and_upsert
# ---------------------------------------------------------------------------


class TestEmbedAndUpsert:
    def test_upsert_stores_document(self, agent: RetrievalAgent) -> None:
        """After upsert the collection count should be 1."""
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Buy groceries from the supermarket")
        assert agent._collection.count() == 1

    def test_upsert_multiple_documents(self, agent: RetrievalAgent) -> None:
        """Each upsert with a distinct ID increases the count."""
        for i in range(5):
            agent.embed_and_upsert(_new_id(), f"Task number {i}")
        assert agent._collection.count() == 5

    def test_upsert_same_id_does_not_increase_count(self, agent: RetrievalAgent) -> None:
        """Upserting the same task_id twice should replace, not duplicate."""
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Original description")
        agent.embed_and_upsert(task_id, "Updated description")
        assert agent._collection.count() == 1

    def test_upsert_returns_none(self, agent: RetrievalAgent) -> None:
        result = agent.embed_and_upsert(_new_id(), "Some task")
        assert result is None


# ---------------------------------------------------------------------------
# Unit tests — search returns top-k
# ---------------------------------------------------------------------------


class TestSearchTopK:
    def test_search_returns_search_hit_objects(self, agent: RetrievalAgent) -> None:
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Write a report on quarterly earnings")
        results = agent.search("quarterly report", top_k=1)
        assert len(results) == 1
        assert isinstance(results[0], SearchHit)

    def test_search_returns_at_most_top_k(self, agent: RetrievalAgent) -> None:
        """With 10 documents and top_k=3, only 3 results are returned."""
        for i in range(10):
            agent.embed_and_upsert(_new_id(), f"Task description number {i}")
        results = agent.search("task description", top_k=3)
        assert len(results) == 3

    def test_search_score_is_float_in_range(self, agent: RetrievalAgent) -> None:
        """Cosine similarity scores should be in [0, 1]."""
        agent.embed_and_upsert(_new_id(), "Schedule a meeting with the team")
        results = agent.search("team meeting", top_k=1)
        assert len(results) == 1
        score = results[0].score
        assert isinstance(score, float)
        # Allow a small tolerance for floating-point rounding
        assert -0.01 <= score <= 1.01

    def test_search_top_result_has_correct_task_id(self, agent: RetrievalAgent) -> None:
        """The task_id stored in the hit should match what was upserted."""
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Prepare the annual budget spreadsheet")
        results = agent.search("annual budget", top_k=1)
        assert results[0].task.id == task_id

    def test_search_empty_collection_returns_empty_list(self, agent: RetrievalAgent) -> None:
        results = agent.search("anything", top_k=5)
        assert results == []


# ---------------------------------------------------------------------------
# Unit tests — fewer-than-k returns all
# ---------------------------------------------------------------------------


class TestSearchFewerThanK:
    def test_fewer_docs_than_top_k_returns_all(self, agent: RetrievalAgent) -> None:
        """If collection has 2 items and top_k=5, return 2 results."""
        agent.embed_and_upsert(_new_id(), "First task description")
        agent.embed_and_upsert(_new_id(), "Second task description")
        results = agent.search("task", top_k=5)
        assert len(results) == 2

    def test_single_doc_top_k_10_returns_one(self, agent: RetrievalAgent) -> None:
        agent.embed_and_upsert(_new_id(), "Only one task in the collection")
        results = agent.search("task", top_k=10)
        assert len(results) == 1

    def test_top_k_zero_returns_empty(self, agent: RetrievalAgent) -> None:
        """top_k=0 should return an empty list (min(0, n) == 0)."""
        agent.embed_and_upsert(_new_id(), "Some task")
        results = agent.search("task", top_k=0)
        assert results == []


# ---------------------------------------------------------------------------
# Unit tests — re-embed on update
# ---------------------------------------------------------------------------


class TestReEmbedOnUpdate:
    def test_update_changes_document_text(self, agent: RetrievalAgent) -> None:
        """After re-upserting with a new description, the stored document
        should reflect the updated text."""
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Original task description")
        agent.embed_and_upsert(task_id, "Completely different updated description")

        # The collection should still have exactly one entry
        assert agent._collection.count() == 1

        # Retrieve the stored document text directly
        result = agent._collection.get(ids=[task_id], include=["documents"])
        assert result["documents"][0] == "Completely different updated description"

    def test_updated_task_is_top_result_for_new_query(self, agent: RetrievalAgent) -> None:
        """After updating, searching with the new description should return
        the updated task as the top result."""
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Buy milk and eggs")
        # Update to a completely different topic
        agent.embed_and_upsert(task_id, "Review the quarterly financial report")

        results = agent.search("quarterly financial report", top_k=1)
        assert len(results) == 1
        assert results[0].task.id == task_id


# ---------------------------------------------------------------------------
# Unit tests — delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_removes_document(self, agent: RetrievalAgent) -> None:
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Task to be deleted")
        assert agent._collection.count() == 1
        agent.delete(task_id)
        assert agent._collection.count() == 0

    def test_delete_only_removes_target(self, agent: RetrievalAgent) -> None:
        id1 = _new_id()
        id2 = _new_id()
        agent.embed_and_upsert(id1, "Keep this task")
        agent.embed_and_upsert(id2, "Delete this task")
        agent.delete(id2)
        assert agent._collection.count() == 1
        result = agent._collection.get(ids=[id1])
        assert len(result["ids"]) == 1

    def test_delete_returns_none(self, agent: RetrievalAgent) -> None:
        task_id = _new_id()
        agent.embed_and_upsert(task_id, "Some task")
        result = agent.delete(task_id)
        assert result is None


# ---------------------------------------------------------------------------
# Property-based test — Property 4: Task retrieval round-trip
# ---------------------------------------------------------------------------


@given(st.text(min_size=1, max_size=500))
@settings(max_examples=100)
def test_retrieval_round_trip(description: str) -> None:
    """
    **Validates: Requirements 4.1, 4.2, 12.5**

    Feature: productivity-mcp, Property 4

    For any non-empty task description, embedding it, upserting it into
    ChromaDB, then querying ChromaDB with the same description string SHALL
    return that task as the top result with the highest similarity score.
    """
    client = chromadb.EphemeralClient()
    # Use a unique collection name to avoid cross-example contamination
    collection_name = f"tasks_{uuid.uuid4().hex}"
    agent = RetrievalAgent(client=client, collection_name=collection_name)

    task_id = str(uuid.uuid4())
    agent.embed_and_upsert(task_id, description)

    results = agent.search(description, top_k=1)

    assert len(results) == 1, "Expected exactly one result"
    assert results[0].task.id == task_id, (
        f"Expected top result to be task {task_id!r}, "
        f"got {results[0].task.id!r}"
    )
