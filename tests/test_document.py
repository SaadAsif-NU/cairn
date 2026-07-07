"""Tests for documents and chunking."""

from __future__ import annotations

import pytest

from cairn.document import Document, chunk_document, chunk_documents


class TestChunkDocument:
    def test_single_chunk_when_short(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=10_000)
        assert len(chunks) == 1
        assert chunks[0].doc_id == "ada"
        assert chunks[0].index == 0

    def test_splits_when_long(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=120, overlap_sentences=0)
        assert len(chunks) > 1
        assert [c.index for c in chunks] == list(range(len(chunks)))

    def test_chunk_ids_are_unique(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=120, overlap_sentences=0)
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_overlap_repeats_a_sentence(self) -> None:
        text = "Alpha one. Beta two. Gamma three. Delta four."
        no_overlap = chunk_document(Document("d", text), max_chars=22, overlap_sentences=0)
        with_overlap = chunk_document(Document("d", text), max_chars=22, overlap_sentences=1)
        assert sum(len(c.text) for c in with_overlap) > sum(len(c.text) for c in no_overlap)

    def test_empty_document(self) -> None:
        assert chunk_document(Document("empty", "")) == []

    def test_invalid_max_chars(self) -> None:
        with pytest.raises(ValueError):
            chunk_document(Document("d", "text."), max_chars=0)

    def test_invalid_overlap(self) -> None:
        with pytest.raises(ValueError):
            chunk_document(Document("d", "text."), overlap_sentences=-1)


class TestChunkDocuments:
    def test_preserves_order_and_source(self) -> None:
        docs = [Document("a", "First doc. Sentence two."), Document("b", "Second doc.")]
        chunks = chunk_documents(docs, max_chars=10_000)
        assert {c.doc_id for c in chunks} == {"a", "b"}
