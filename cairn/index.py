"""Lightweight search indexes over strings, keyed by an arbitrary id.

Two complementary indexes seed graph retrieval:

* :class:`VectorIndex` embeds each item with the hashing vectorizer and ranks by
  cosine similarity, catching paraphrases and fuzzy matches.
* :class:`KeywordIndex` is a classic TF-IDF inverted index, catching exact term
  overlap that a low-dimensional hash can blur.

Both map ``id -> score`` and return results sorted by descending score with ids
breaking ties, so retrieval is deterministic.
"""

from __future__ import annotations

import math

import numpy as np

from cairn.embedding import HashingVectorizer, cosine_matrix
from cairn.text import tokenize


class VectorIndex:
    """Embeds items and ranks them against a query by cosine similarity."""

    def __init__(self, vectorizer: HashingVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or HashingVectorizer()
        self.ids: list[str] = []
        self.matrix: np.ndarray = np.zeros((0, self.vectorizer.dim), dtype=np.float32)

    def build(self, items: list[tuple[str, str]]) -> VectorIndex:
        """Index ``(id, text)`` pairs. Returns self for chaining."""
        self.ids = [item_id for item_id, _ in items]
        self.matrix = self.vectorizer.embed_all([text for _, text in items])
        return self

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = cosine_matrix(self.vectorizer.embed(query), self.matrix)
        return _top_k(self.ids, scores, k)


class KeywordIndex:
    """A TF-IDF inverted index over tokenized item text."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self._postings: dict[str, dict[str, int]] = {}
        self._idf: dict[str, float] = {}

    def build(self, items: list[tuple[str, str]]) -> KeywordIndex:
        """Index ``(id, text)`` pairs. Returns self for chaining."""
        self.ids = [item_id for item_id, _ in items]
        self._postings = {}
        document_frequency: dict[str, int] = {}
        for item_id, text in items:
            seen: set[str] = set()
            for token in tokenize(text):
                self._postings.setdefault(token, {})
                self._postings[token][item_id] = self._postings[token].get(item_id, 0) + 1
                seen.add(token)
            for token in seen:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        total = max(len(self.ids), 1)
        # Smoothed idf keeps common terms from dominating without going negative.
        self._idf = {
            token: math.log((1 + total) / (1 + df)) + 1.0
            for token, df in document_frequency.items()
        }
        return self

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for token in tokenize(query):
            idf = self._idf.get(token)
            if idf is None:
                continue
            for item_id, tf in self._postings.get(token, {}).items():
                scores[item_id] = scores.get(item_id, 0.0) + (1.0 + math.log(tf)) * idf
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]


def _top_k(ids: list[str], scores: np.ndarray, k: int) -> list[tuple[str, float]]:
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))
    return [(ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]
