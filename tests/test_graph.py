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


class TestMergeEntity:
    def test_transfers_evidence(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Turing", chunk_id="c0", count=3)
        g.add_entity("Alan Turing", chunk_id="c1", count=2)
        g.merge_entity("turing", "alan turing", prefer_name="Alan Turing")
        assert not g.has_entity("turing")
        merged = g.get_entity("alan turing")
        assert merged.mentions == 5
        assert merged.chunk_ids == {"c0", "c1"}
        assert merged.name == "Alan Turing"  # pinned despite "Turing" being frequent

    def test_repoints_relations_and_drops_self_loops(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("Turing", "Bombe", "designed")
        g.add_relation("Alan Turing", "Turing", "same as")  # becomes a self-loop
        g.merge_entity("turing", "alan turing")
        assert g.neighbors("alan turing") == {"bombe"}
        assert all(r.source != r.target for r in g.relations())

    def test_merges_duplicate_edges(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("Turing", "Bombe", "designed", weight=1)
        g.add_relation("Alan Turing", "Bombe", "designed", weight=1)
        g.merge_entity("turing", "alan turing")
        edges = g.relations_between("alan turing", "bombe")
        assert len(edges) == 1
        assert edges[0].weight == 2

    def test_noop_on_missing(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("A")
        g.merge_entity("a", "missing")  # should not raise
        assert g.has_entity("a")


class TestResolveAliases:
    def test_merges_unique_surname(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("Ada Lovelace", "Analytical Engine", "wrote for")
        g.add_entity("Lovelace", count=2)
        assert g.resolve_aliases() == 1
        assert not g.has_entity("lovelace")
        assert g.has_entity("ada lovelace")

    def test_leaves_ambiguous_token(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Analytical Engine")
        g.add_entity("Difference Engine")
        g.add_entity("Engine", count=1)
        # "engine" is the last token of two entities, so it must not merge.
        assert g.resolve_aliases() == 0
        assert g.has_entity("engine")

    def test_chain_resolves_to_fixpoint(self) -> None:
        # "Neumann" is ambiguous until "von Neumann" folds into the full name;
        # a single resolve_aliases call should collapse all three.
        g = KnowledgeGraph()
        g.add_relation("John von Neumann", "EDVAC", "designed")
        g.add_entity("von Neumann", count=2)
        g.add_entity("Neumann", count=1)
        merged = g.resolve_aliases()
        assert merged == 2
        assert g.has_entity("john von neumann")
        assert not g.has_entity("von neumann")
        assert not g.has_entity("neumann")

    def test_ignores_overlong_span(self) -> None:
        # A five-token extraction artifact must not swallow a clean short name.
        g = KnowledgeGraph()
        g.add_entity("Second World War Grace Hopper")
        g.add_entity("Grace Hopper", count=3)
        assert g.resolve_aliases() == 0
        assert g.has_entity("grace hopper")
