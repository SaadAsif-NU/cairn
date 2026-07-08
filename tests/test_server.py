"""Tests for the graph explorer's HTTP API.

Uses FastAPI's TestClient, which requires the ``server`` extra; the module is
skipped otherwise so the core test run never depends on it.
"""

from __future__ import annotations

import pytest

from cairn.engine import GraphRAG

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from cairn.server.app import SAMPLE_QUESTIONS, create_app  # noqa: E402

_DOCS = [
    "Ada Lovelace worked with Charles Babbage on the Analytical Engine. "
    "Ada Lovelace wrote the first algorithm for the Analytical Engine.",
    "Charles Babbage designed the Analytical Engine, a mechanical computer.",
]


@pytest.fixture
def client() -> TestClient:
    rag = GraphRAG.from_texts(_DOCS)
    return TestClient(create_app(rag))


class TestApi:
    def test_graph_payload(self, client: TestClient) -> None:
        data = client.get("/api/graph").json()
        assert data["nodes"] and data["edges"]
        assert {"id", "name", "type", "score", "community"} <= set(data["nodes"][0])

    def test_info(self, client: TestClient) -> None:
        data = client.get("/api/info").json()
        assert data["stats"]["entities"] >= 1
        assert data["samples"] == SAMPLE_QUESTIONS

    def test_query_ok(self, client: TestClient) -> None:
        data = client.post(
            "/api/query",
            json={"question": "How are Ada Lovelace and the Analytical Engine connected?"},
        ).json()
        assert data["ok"] is True
        assert "subgraph" in data and "path" in data
        assert "nodes" in data["subgraph"]

    def test_query_empty(self, client: TestClient) -> None:
        res = client.post("/api/query", json={"question": "  "})
        assert res.status_code == 400
        assert res.json()["ok"] is False

    def test_index_served(self, client: TestClient) -> None:
        res = client.get("/")
        assert res.status_code == 200
        assert "cairn" in res.text.lower()


class TestMaxNodes:
    def test_caps_node_count(self) -> None:
        rag = GraphRAG.from_texts(_DOCS)
        app = create_app(rag, max_nodes=2)
        client = TestClient(app)
        assert len(client.get("/api/graph").json()["nodes"]) <= 2
