"""Tests for the shared text utilities."""

from __future__ import annotations

from cairn.text import (
    is_stopword,
    normalize_key,
    sentences,
    stable_hash,
    tokenize,
)


class TestTokenize:
    def test_lowercases_and_splits(self) -> None:
        assert tokenize("Ada Lovelace, 1843!") == ["ada", "lovelace", "1843"]

    def test_keeps_apostrophes(self) -> None:
        assert tokenize("Babbage's engine") == ["babbage's", "engine"]

    def test_empty(self) -> None:
        assert tokenize("   ") == []


class TestSentences:
    def test_splits_on_terminals(self) -> None:
        text = "First one. Second one! Third one?"
        assert sentences(text) == ["First one.", "Second one!", "Third one?"]

    def test_does_not_split_abbreviation_midword(self) -> None:
        # No trailing space + capital, so it stays one sentence.
        assert sentences("see e.g. this") == ["see e.g. this"]

    def test_single_sentence(self) -> None:
        assert sentences("no terminal punctuation") == ["no terminal punctuation"]

    def test_empty(self) -> None:
        assert sentences("") == []


class TestStableHash:
    def test_deterministic(self) -> None:
        assert stable_hash("cairn") == stable_hash("cairn")

    def test_differs_by_input(self) -> None:
        assert stable_hash("a") != stable_hash("b")

    def test_is_64_bit(self) -> None:
        assert 0 <= stable_hash("anything") < 2**64


class TestMisc:
    def test_is_stopword(self) -> None:
        assert is_stopword("The")
        assert not is_stopword("Babbage")

    def test_normalize_key(self) -> None:
        assert normalize_key("  Ada   Lovelace ") == "ada lovelace"
        assert normalize_key("Babbage's") == "babbage"
