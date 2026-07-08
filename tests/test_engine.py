"""Tests for the retriever and the GraphRAG engine."""

from __future__ import annotations

import pytest

from cairn.document import Document
from cairn.engine import GraphRAG

_DOCS = [
    Document(
        "ada",
        "Ada Lovelace was an English mathematician. "
        "She worked with Charles Babbage on the Analytical Engine. "
        "Ada Lovelace wrote the first algorithm intended for the Analytical Engine.",
    ),
    Document(
        "babbage",
        "Charles Babbage designed the Analytical Engine. "
        "The Analytical Engine was a proposed mechanical general-purpose computer.",
    ),
    Document(
        "byron",
        "Ada Lovelace was the daughter of Lord Byron. Lord Byron was a poet.",
    ),
]


@pytest.fixture
def rag() -> GraphRAG:
    return GraphRAG.build(_DOCS, max_chars=200)


class TestBuild:
    def test_graph_populated(self, rag: GraphRAG) -> None:
        assert rag.graph.has_entity("ada lovelace")
        assert rag.graph.has_entity("analytical engine")

    def test_pagerank_and_communities(self, rag: GraphRAG) -> None:
        assert abs(sum(rag.pagerank.values()) - 1.0) < 1e-6
        assert len(rag.communities) == rag.graph.num_entities

    def test_from_texts(self) -> None:
        rag = GraphRAG.from_texts(["Ada Lovelace met Charles Babbage."])
        assert rag.graph.has_entity("ada lovelace")


class TestQuery:
    def test_finds_reasoning_path(self, rag: GraphRAG) -> None:
        answer = rag.query("How are Ada Lovelace and the Analytical Engine connected?")
        assert "ada lovelace" in [p.lower() for p in answer.path]
        assert "analytical engine" in [p.lower() for p in answer.path]

    def test_answer_cites_evidence(self, rag: GraphRAG) -> None:
        answer = rag.query("Who designed the Analytical Engine?")
        assert "Babbage" in answer.text
        assert answer.citations

    def test_reasoning_narration(self, rag: GraphRAG) -> None:
        answer = rag.query("How are Ada Lovelace and the Analytical Engine connected?")
        assert "-[" in answer.reasoning and "]->" in answer.reasoning

    def test_subgraph_payload_shape(self, rag: GraphRAG) -> None:
        answer = rag.query("Tell me about Charles Babbage")
        sub = answer.subgraph
        assert {"nodes", "edges", "path"} <= set(sub)
        assert all({"id", "name", "type", "score", "community"} <= set(n) for n in sub["nodes"])
        assert any(n["seed"] for n in sub["nodes"])

    def test_no_match_is_graceful(self, rag: GraphRAG) -> None:
        answer = rag.query("What is the capital of France?")
        assert isinstance(answer.text, str)
        assert answer.text  # never empty

    def test_to_dict(self, rag: GraphRAG) -> None:
        payload = rag.query("Who was Lord Byron?").to_dict()
        assert {"question", "text", "reasoning", "path", "citations", "subgraph"} == set(payload)

    def test_answerer_hook_used(self, rag: GraphRAG) -> None:
        seen: dict[str, str] = {}

        def fake_answerer(question: str, context: str) -> str:
            seen["question"] = question
            seen["context"] = context
            return "LLM answer"

        answer = rag.query("Who designed the Analytical Engine?", answerer=fake_answerer)
        assert answer.text == "LLM answer"
        assert "Reasoning path" in seen["context"]  # graph evidence passed through


class TestGraphPayload:
    def test_full_payload_shape(self, rag: GraphRAG) -> None:
        payload = rag.graph_payload()
        assert len(payload["nodes"]) == rag.graph.num_entities
        assert all(
            {"id", "name", "type", "score", "community", "mentions"} <= set(n)
            for n in payload["nodes"]
        )
        assert all({"source", "target", "label", "weight"} <= set(e) for e in payload["edges"])

    def test_max_nodes_keeps_top_ranked(self, rag: GraphRAG) -> None:
        payload = rag.graph_payload(max_nodes=3)
        assert len(payload["nodes"]) == 3
        # Every edge stays within the retained node set.
        kept = {n["id"] for n in payload["nodes"]}
        assert all(e["source"] in kept and e["target"] in kept for e in payload["edges"])

    def test_stats(self, rag: GraphRAG) -> None:
        stats = rag.stats()
        assert stats["entities"] == rag.graph.num_entities
        assert stats["relations"] == rag.graph.num_relations
        assert stats["chunks"] >= 1
        assert stats["communities"] >= 1


class TestPersistence:
    def test_save_and_load_roundtrip(self, rag: GraphRAG, tmp_path) -> None:  # type: ignore[no-untyped-def]
        rag.save(tmp_path / "bundle")
        restored = GraphRAG.load(tmp_path / "bundle")
        assert restored.graph.num_entities == rag.graph.num_entities
        assert restored.chunk_texts == rag.chunk_texts

    def test_reloaded_answers_match(self, rag: GraphRAG, tmp_path) -> None:  # type: ignore[no-untyped-def]
        question = "How are Ada Lovelace and the Analytical Engine connected?"
        before = rag.query(question).text
        rag.save(tmp_path / "bundle")
        after = GraphRAG.load(tmp_path / "bundle").query(question).text
        assert before == after
