"""Tests for the vector and keyword indexes."""

from __future__ import annotations

from cairn.index import KeywordIndex, VectorIndex

_ITEMS = [
    ("e1", "Ada Lovelace mathematician programmer"),
    ("e2", "Charles Babbage inventor engine"),
    ("e3", "Analytical Engine mechanical computer"),
]


class TestVectorIndex:
    def test_finds_relevant(self) -> None:
        index = VectorIndex().build(_ITEMS)
        results = index.search("mechanical computer engine", k=2)
        assert results
        assert results[0][0] == "e3"

    def test_empty_index(self) -> None:
        assert VectorIndex().search("anything") == []

    def test_respects_k(self) -> None:
        index = VectorIndex().build(_ITEMS)
        assert len(index.search("engine", k=1)) <= 1

    def test_scores_descending(self) -> None:
        index = VectorIndex().build(_ITEMS)
        scores = [s for _, s in index.search("engine computer", k=3)]
        assert scores == sorted(scores, reverse=True)


class TestKeywordIndex:
    def test_exact_term_match(self) -> None:
        index = KeywordIndex().build(_ITEMS)
        results = index.search("programmer", k=3)
        assert results[0][0] == "e1"

    def test_idf_favors_rare_terms(self) -> None:
        items = [
            ("a", "engine common common"),
            ("b", "programmer common common"),
        ]
        index = KeywordIndex().build(items)
        # "programmer" is rarer than "common", so it should pick b decisively.
        assert index.search("programmer")[0][0] == "b"

    def test_unknown_query_terms(self) -> None:
        index = KeywordIndex().build(_ITEMS)
        assert index.search("zzz qqq") == []

    def test_deterministic_order(self) -> None:
        index = KeywordIndex().build(_ITEMS)
        assert index.search("engine") == index.search("engine")
