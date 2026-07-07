"""Small, dependency-free text utilities shared across the pipeline.

Everything here is deliberately simple and deterministic: a word tokenizer, a
naive sentence splitter, a stable string hash (so vectors are reproducible
across processes, unlike Python's salted ``hash``), and a stopword list. No
external NLP library is used anywhere in cairn.
"""

from __future__ import annotations

import re

# A compact English stopword list, enough to strip filler from relation
# phrases and down-weight common tokens without a linguistics dependency.
STOPWORDS: frozenset[str] = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "however",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "after",
        "again",
        "all",
        "also",
        "am",
        "another",
        "any",
        "because",
        "before",
        "between",
        "both",
        "during",
        "each",
        "few",
        "more",
        "most",
        "no",
        "not",
        "now",
        "only",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "some",
        "such",
        "through",
        "under",
        "up",
        "very",
        "we",
        "while",
    ]
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def tokenize(text: str) -> list[str]:
    """Split text into lowercased word tokens."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation.

    A regex-based splitter: it breaks after ``.!?`` when the next character
    begins a new sentence. Good enough for well-formed prose and, crucially,
    deterministic.
    """
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def is_stopword(token: str) -> bool:
    return token.lower() in STOPWORDS


def stable_hash(token: str) -> int:
    """A process-stable 64-bit FNV-1a hash.

    Python's built-in ``hash`` is randomized per process (PYTHONHASHSEED), which
    would make hashed embeddings non-reproducible across runs. FNV-1a is tiny,
    fast, and fixed.
    """
    h = 0xCBF29CE484222325
    for byte in token.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def normalize_key(name: str) -> str:
    """Canonical key for an entity surface form (case- and space-insensitive)."""
    collapsed = re.sub(r"\s+", " ", name).strip().lower()
    # Drop a trailing possessive so "Babbage's" and "Babbage" unify.
    if collapsed.endswith("'s"):
        collapsed = collapsed[:-2]
    return collapsed
