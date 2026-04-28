"""
Retrieval Agent — manages ChromaDB vector storage and semantic search.

Provides:
- embed_and_upsert: embed a task description and store it in ChromaDB
- search: embed a query and return the top-k most similar tasks
- delete: remove a task vector from ChromaDB

The embedder (sentence-transformers all-MiniLM-L6-v2) is imported from
rag.embedder where it is initialized once at module level.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import chromadb

from agents.task_agent import Task, TaskStatus
from rag.embedder import embed


# ---------------------------------------------------------------------------
# Domain model
# ---------------------------------------------------------------------------

@dataclass
class SearchHit:
    """A single result from a semantic search query.

    Attributes
    ----------
    task:
        The matching Task object reconstructed from ChromaDB metadata.
    score:
        Cosine similarity score in the range [0, 1].  Higher is more similar.
    """

    task: Task
    score: float


# ---------------------------------------------------------------------------
# RetrievalAgent
# ---------------------------------------------------------------------------

_COLLECTION_NAME = "tasks"


class RetrievalAgent:
    """Manages the ChromaDB collection for semantic task retrieval.

    Parameters
    ----------
    persist_dir:
        Path to the directory where ChromaDB persists its data.
        Pass ``None`` to use an ephemeral (in-memory) client — useful for
        tests.  When *client* is provided directly, *persist_dir* is ignored.
    client:
        Optional pre-constructed ChromaDB client.  When supplied the agent
        uses it directly (useful for tests using ``chromadb.EphemeralClient()``).
    collection_name:
        Name of the ChromaDB collection to use.  Defaults to ``"tasks"``.
        Override in tests to get an isolated collection per test.
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_data",
        client: Optional[chromadb.ClientAPI] = None,
        collection_name: str = _COLLECTION_NAME,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            self._client = chromadb.PersistentClient(path=persist_dir)

        # get_or_create_collection is idempotent — safe to call on every init
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_and_upsert(self, task_id: str, description: str) -> None:
        """Embed *description* and upsert the vector into ChromaDB.

        If a document with *task_id* already exists it is replaced (re-embed
        on update).

        Parameters
        ----------
        task_id:
            The UUID of the task — used as the ChromaDB document ID.
        description:
            The task description text to embed.
        """
        vector = embed(description)
        self._collection.upsert(
            ids=[task_id],
            embeddings=[vector],
            documents=[description],
            metadatas=[{"task_id": task_id, "status": TaskStatus.PENDING.value}],
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Embed *query* and return the top-k most similar tasks.

        If the collection contains fewer items than *top_k*, all available
        results are returned rather than raising an error.

        Parameters
        ----------
        query:
            Natural-language search string.
        top_k:
            Maximum number of results to return (default 5).

        Returns
        -------
        list[SearchHit]
            Ordered by descending cosine similarity score.
        """
        # Clamp top_k to the actual collection size to avoid ChromaDB errors
        if top_k <= 0:
            return []

        collection_size = self._collection.count()
        if collection_size == 0:
            return []

        n_results = min(top_k, collection_size)
        query_vector = embed(query)

        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[SearchHit] = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            # ChromaDB cosine space returns distances in [0, 2]; convert to
            # similarity score in [0, 1]: score = 1 - distance
            score = float(1.0 - distance)

            task = Task(
                id=doc_id,
                description=document,
                status=TaskStatus(metadata.get("status", TaskStatus.PENDING.value)),
                created_at=datetime.now(timezone.utc),
                updated_at=None,
            )
            hits.append(SearchHit(task=task, score=score))

        return hits

    def delete(self, task_id: str) -> None:
        """Remove the vector for *task_id* from ChromaDB.

        Parameters
        ----------
        task_id:
            The UUID of the task whose vector should be deleted.
        """
        self._collection.delete(ids=[task_id])
