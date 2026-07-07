"""Tests for the rule-based entity and relation extractor."""

from __future__ import annotations

from cairn.document import Document, chunk_document
from cairn.extract import RuleBasedExtractor, build_graph


def _names(extraction) -> set[str]:  # type: ignore[no-untyped-def]
    return {e.surface for e in extraction.entities}


class TestEntityDetection:
    def test_finds_multiword_names(self) -> None:
        ex = RuleBasedExtractor().extract("Ada Lovelace met Charles Babbage.")
        assert "Ada Lovelace" in _names(ex)
        assert "Charles Babbage" in _names(ex)

    def test_keeps_internal_connectors(self) -> None:
        ex = RuleBasedExtractor().extract("He studied at the University of London last year.")
        assert "University of London" in _names(ex)

    def test_strips_trailing_period(self) -> None:
        ex = RuleBasedExtractor().extract("They built the Analytical Engine.")
        assert "Analytical Engine" in _names(ex)

    def test_drops_sentence_initial_common_word(self) -> None:
        ex = RuleBasedExtractor().extract("The engine was fast.")
        # "The" is trimmed and "engine" is lowercase, so nothing is an entity.
        assert _names(ex) == set()

    def test_type_person_from_title(self) -> None:
        ex = RuleBasedExtractor().extract("This concerns Lord Byron directly.")
        types = {e.surface: e.type for e in ex.entities}
        assert types.get("Lord Byron") == "PERSON"

    def test_type_org_from_cue(self) -> None:
        ex = RuleBasedExtractor().extract("She joined the Analytical Society in Cambridge.")
        types = {e.surface: e.type for e in ex.entities}
        assert types.get("Analytical Society") == "ORG"


class TestRelationDetection:
    def test_relation_label_from_between_text(self) -> None:
        ex = RuleBasedExtractor().extract("Charles Babbage designed the Analytical Engine.")
        labels = {(r.source, r.target): r.label for r in ex.relations}
        assert labels.get(("Charles Babbage", "Analytical Engine")) == "designed"

    def test_relation_falls_back_to_related_to(self) -> None:
        ex = RuleBasedExtractor().extract("Ada Lovelace and Charles Babbage.")
        assert any(r.label == "related to" for r in ex.relations)

    def test_no_relation_without_two_entities(self) -> None:
        ex = RuleBasedExtractor().extract("The machine was clever.")
        assert ex.relations == []


class TestBuildGraph:
    def test_builds_connected_graph(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=10_000)
        graph = build_graph(chunks)
        assert graph.has_entity("ada lovelace")
        assert graph.has_entity("charles babbage")
        # Babbage and the Analytical Engine should be linked.
        assert graph.neighbors("charles babbage")

    def test_evidence_chunks_recorded(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=120, overlap_sentences=0)
        graph = build_graph(chunks)
        ada = graph.get_entity("ada lovelace")
        assert len(ada.chunk_ids) >= 1

    def test_deterministic(self, ada_document: Document) -> None:
        chunks = chunk_document(ada_document, max_chars=10_000)
        a = build_graph(chunks).to_dict()
        b = build_graph(chunks).to_dict()
        assert a == b
