"""Tests for the knowledge graph."""

from __future__ import annotations

import pytest

from cairn.graph import GENERIC_TYPE, KnowledgeGraph


class TestEntities:
    def test_add_and_get(self) -> None:
        g = KnowledgeGraph()
        key = g.add_entity("Ada Lovelace", "PERSON", chunk_id="c0")
        assert key == "ada lovelace"
        entity = g.get_entity(key)
        assert entity.name == "Ada Lovelace"
        assert entity.type == "PERSON"
        assert entity.mentions == 1
        assert "c0" in entity.chunk_ids

    def test_merge_accumulates_mentions(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Ada Lovelace", chunk_id="c0")
        g.add_entity("Ada Lovelace", chunk_id="c1")
        entity = g.get_entity("ada lovelace")
        assert entity.mentions == 2
        assert entity.chunk_ids == {"c0", "c1"}

    def test_display_name_is_most_common_alias(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("ada lovelace")
        g.add_entity("Ada Lovelace")
        g.add_entity("Ada Lovelace")
        assert g.get_entity("ada lovelace").name == "Ada Lovelace"

    def test_specific_type_upgrades_generic(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Engine")  # defaults to generic
        g.add_entity("Engine", "WORK")
        assert g.get_entity("engine").type == "WORK"

    def test_specific_type_not_downgraded(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Ada", "PERSON")
        g.add_entity("Ada", GENERIC_TYPE)
        assert g.get_entity("ada").type == "PERSON"

    def test_empty_name_rejected(self) -> None:
        with pytest.raises(ValueError):
            KnowledgeGraph().add_entity("   ")


class TestRelations:
    def test_add_relation_creates_endpoints(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("Ada Lovelace", "Charles Babbage", "worked with", chunk_id="c0")
        assert g.num_entities == 2
        assert g.num_relations == 1
        rel = g.relations()[0]
        assert rel.label == "worked with"
        assert rel.chunk_ids == {"c0"}

    def test_merge_accumulates_weight(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        g.add_relation("A", "B", "knows")
        assert g.relations()[0].weight == 2

    def test_different_labels_are_distinct_edges(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        g.add_relation("A", "B", "funds")
        assert g.num_relations == 2

    def test_self_loops_skipped(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("Ada", "Ada", "self")
        assert g.num_relations == 0

    def test_neighbors_are_undirected(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        assert g.neighbors("a") == {"b"}
        assert g.neighbors("b") == {"a"}

    def test_degree_and_incident(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        g.add_relation("A", "C", "knows")
        assert g.degree("a") == 2
        assert len(g.relations_of("a")) == 2

    def test_relations_between(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        g.add_relation("B", "A", "funds")
        assert len(g.relations_between("a", "b")) == 2


class TestSerialization:
    def test_roundtrip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        g = KnowledgeGraph()
        g.add_entity("Ada Lovelace", "PERSON", chunk_id="c0")
        g.add_relation("Ada Lovelace", "Charles Babbage", "worked with", chunk_id="c0")
        path = tmp_path / "graph.json"
        g.save(path)

        restored = KnowledgeGraph.load(path)
        assert restored.num_entities == g.num_entities
        assert restored.num_relations == g.num_relations
        assert restored.get_entity("ada lovelace").type == "PERSON"
        assert restored.neighbors("ada lovelace") == {"charles babbage"}
        assert restored.relations()[0].chunk_ids == {"c0"}

    def test_to_dict_shape(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        data = g.to_dict()
        assert {"entities", "relations"} == set(data)

    def test_repr(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "knows")
        assert "entities=2" in repr(g)
