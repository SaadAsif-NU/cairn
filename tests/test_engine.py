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
