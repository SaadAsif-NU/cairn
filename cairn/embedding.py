"""A self-contained hashing vectorizer for offline semantic similarity.

cairn needs to compare text without downloading a model or calling an API, so
embeddings are produced by the *hashing trick*: each token is mapped to a bucket
in a fixed-width vector by a stable hash, term frequencies are accumulated with
sublinear scaling, and the vector is L2-normalized so that a dot product is a
cosine similarity. It is not a transformer, but it is deterministic, dependency
free, and good enough to seed graph retrieval. The interface is small so a real
embedding model can be dropped in later.
"""

from __future__ import annotations

import math

import numpy as np

from cairn.text import stable_hash, tokenize


class HashingVectorizer:
    """Turns text into a fixed-width, L2-normalized vector via the hashing trick."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        """Embed a single string into a unit-length vector."""
        vector = np.zeros(self.dim, dtype=np.float32)
        counts: dict[int, int] = {}
        for token in tokenize(text):
            bucket = stable_hash(token) % self.dim
            # A sign bit drawn from a second hash reduces collision bias.
            sign = 1.0 if (stable_hash(token + "\x00") & 1) else -1.0
            counts[bucket] = counts.get(bucket, 0)
            vector[bucket] += sign
            counts[bucket] += 1
        # Sublinear term-frequency scaling: 1 + log(tf), applied per bucket.
        for bucket, tf in counts.items():
            if tf > 1:
                vector[bucket] *= (1.0 + math.log(tf)) / tf
        return _l2_normalize(vector)

    def embed_all(self, texts: list[str]) -> np.ndarray:
        """Embed many strings into a ``(len(texts), dim)`` matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts])


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (assumes finite inputs)."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of ``query`` against every row of ``matrix``.

    Rows are assumed L2-normalized (as produced by :meth:`HashingVectorizer`),
    so this is a single matrix-vector product after normalizing the query.
    """
    if matrix.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    q = _l2_normalize(query.astype(np.float32))
    return matrix @ q
