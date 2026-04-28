"""
RAG Embedder — wraps sentence-transformers for text embedding.

The SentenceTransformer model is initialized ONCE at module level so that
the expensive model-load only happens on first import, not on every call.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Module-level singleton — loaded once at startup
# ---------------------------------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed(text: str) -> list[float]:
    """Embed *text* using the all-MiniLM-L6-v2 model.

    Parameters
    ----------
    text:
        The string to embed.  Must be non-empty.

    Returns
    -------
    list[float]
        A 384-dimensional float vector representing the input text.
    """
    vector = model.encode(text, convert_to_numpy=True)
    return vector.tolist()
