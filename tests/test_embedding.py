"""Tests for the hashing vectorizer."""

from __future__ import annotations

import numpy as np
import pytest

from cairn.embedding import HashingVectorizer, cosine, cosine_matrix


class TestHashingVectorizer:
    def test_deterministic(self) -> None:
        v = HashingVectorizer(dim=128)
        assert np.allclose(v.embed("Ada Lovelace"), v.embed("Ada Lovelace"))

    def test_unit_norm(self) -> None:
        v = HashingVectorizer(dim=128)
        vec = v.embed("some words here")
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5

    def test_empty_text_is_zero(self) -> None:
        v = HashingVectorizer(dim=64)
        assert not v.embed("").any()

    def test_similar_texts_closer_than_unrelated(self) -> None:
        v = HashingVectorizer(dim=1024)
        base = v.embed("computer programming and mathematics")
        near = v.embed("mathematics and computer programming")
        far = v.embed("banana bread baking recipe")
        assert cosine(base, near) > cosine(base, far)

    def test_embed_all_shape(self) -> None:
        v = HashingVectorizer(dim=64)
        matrix = v.embed_all(["one", "two", "three"])
        assert matrix.shape == (3, 64)

    def test_embed_all_empty(self) -> None:
        v = HashingVectorizer(dim=64)
        assert v.embed_all([]).shape == (0, 64)

    def test_invalid_dim(self) -> None:
        with pytest.raises(ValueError):
            HashingVectorizer(dim=0)


class TestCosine:
    def test_identical(self) -> None:
        v = HashingVectorizer(dim=128)
        vec = v.embed("hello world")
        assert abs(cosine(vec, vec) - 1.0) < 1e-5

    def test_zero_vector(self) -> None:
        assert cosine(np.zeros(4), np.ones(4)) == 0.0

    def test_cosine_matrix_matches_pairwise(self) -> None:
        v = HashingVectorizer(dim=256)
        query = v.embed("charles babbage")
        rows = v.embed_all(["charles babbage engine", "ada lovelace", "unrelated text"])
        sims = cosine_matrix(query, rows)
        assert sims.shape == (3,)
        assert sims[0] == pytest.approx(cosine(query, rows[0]), abs=1e-5)

    def test_cosine_matrix_empty(self) -> None:
        assert cosine_matrix(np.ones(8), np.zeros((0, 8))).shape == (0,)
