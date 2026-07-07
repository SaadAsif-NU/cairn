"""Tests for the from-scratch graph algorithms."""

from __future__ import annotations

import pytest

from cairn.algorithms import communities, pagerank, path_relations, shortest_path
from cairn.graph import KnowledgeGraph


@pytest.fixture
def chain() -> KnowledgeGraph:
    # A - B - C - D
    g = KnowledgeGraph()
    g.add_relation("A", "B", "r")
    g.add_relation("B", "C", "r")
    g.add_relation("C", "D", "r")
    return g


@pytest.fixture
def two_clusters() -> KnowledgeGraph:
    # Triangle {A,B,C} and triangle {X,Y,Z} joined by a single bridge C-X.
    g = KnowledgeGraph()
    for a, b in [("A", "B"), ("B", "C"), ("A", "C")]:
        g.add_relation(a, b, "r")
    for a, b in [("X", "Y"), ("Y", "Z"), ("X", "Z")]:
        g.add_relation(a, b, "r")
    g.add_relation("C", "X", "bridge")
    return g


class TestShortestPath:
    def test_direct(self, chain: KnowledgeGraph) -> None:
        assert shortest_path(chain, "a", "b") == ["a", "b"]

    def test_multi_hop(self, chain: KnowledgeGraph) -> None:
        assert shortest_path(chain, "a", "d") == ["a", "b", "c", "d"]

    def test_same_node(self, chain: KnowledgeGraph) -> None:
        assert shortest_path(chain, "a", "a") == ["a"]

    def test_unknown_node(self, chain: KnowledgeGraph) -> None:
        assert shortest_path(chain, "a", "zzz") is None

    def test_disconnected(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "r")
        g.add_entity("Island")
        assert shortest_path(g, "a", "island") is None

    def test_path_relations(self, chain: KnowledgeGraph) -> None:
        path = shortest_path(chain, "a", "c")
        rels = path_relations(chain, path)
        assert [r.label for r in rels] == ["r", "r"]
        assert len(rels) == 2


class TestPageRank:
    def test_empty_graph(self) -> None:
        assert pagerank(KnowledgeGraph()) == {}

    def test_single_node(self) -> None:
        g = KnowledgeGraph()
        g.add_entity("Solo")
        assert pagerank(g) == {"solo": 1.0}

    def test_sums_to_one(self, two_clusters: KnowledgeGraph) -> None:
        ranks = pagerank(two_clusters)
        assert abs(sum(ranks.values()) - 1.0) < 1e-6

    def test_central_node_ranks_highest(self) -> None:
        # A star: hub connected to three leaves. The hub should win.
        g = KnowledgeGraph()
        for leaf in ("L1", "L2", "L3"):
            g.add_relation("Hub", leaf, "r")
        ranks = pagerank(g)
        assert max(ranks, key=lambda k: ranks[k]) == "hub"

    def test_deterministic(self, two_clusters: KnowledgeGraph) -> None:
        assert pagerank(two_clusters) == pagerank(two_clusters)

    def test_handles_isolated_node(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "r")
        g.add_entity("Lonely")
        ranks = pagerank(g)
        assert "lonely" in ranks
        assert abs(sum(ranks.values()) - 1.0) < 1e-6


class TestCommunities:
    def test_empty(self) -> None:
        assert communities(KnowledgeGraph()) == {}

    def test_two_clusters_separated(self, two_clusters: KnowledgeGraph) -> None:
        labels = communities(two_clusters)
        # The two triangles should land in different communities.
        assert labels["a"] == labels["b"] == labels["c"]
        assert labels["x"] == labels["y"] == labels["z"]
        assert labels["a"] != labels["x"]

    def test_ids_are_contiguous(self, two_clusters: KnowledgeGraph) -> None:
        labels = communities(two_clusters)
        assert set(labels.values()) == {0, 1}

    def test_deterministic(self, two_clusters: KnowledgeGraph) -> None:
        assert communities(two_clusters) == communities(two_clusters)

    def test_isolated_node_keeps_own_label(self) -> None:
        g = KnowledgeGraph()
        g.add_relation("A", "B", "r")
        g.add_entity("Island")
        labels = communities(g)
        assert labels["island"] != labels["a"]
