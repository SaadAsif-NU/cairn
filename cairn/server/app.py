"""FastAPI application backing the knowledge-graph explorer.

The endpoints are a thin layer over a built :class:`~cairn.engine.GraphRAG`:
serve the whole graph for the initial render, answer a question (returning the
answer plus the retrieved subgraph and reasoning path), and report corpus stats.
Everything is plain JSON so the browser can drive the visualization directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cairn import __version__
from cairn.engine import GraphRAG

_STATIC_DIR = Path(__file__).parent / "static"

SAMPLE_QUESTIONS = [
    "How are Ada Lovelace and the Analytical Engine connected?",
    "What did Alan Turing contribute to computer science?",
    "How is John von Neumann related to Alan Turing?",
    "Who designed the Analytical Engine?",
    "What is Grace Hopper known for?",
]


def create_app(rag: GraphRAG, max_nodes: int | None = 120) -> Any:
    """Build the FastAPI app serving ``rag``.

    FastAPI is imported lazily so the core package never depends on it.
    """
    from fastapi import Body, FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="cairn graph explorer", version=__version__)

    @app.get("/api/graph")
    def graph() -> dict[str, Any]:
        return rag.graph_payload(max_nodes=max_nodes)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {"stats": rag.stats(), "samples": SAMPLE_QUESTIONS}

    @app.post("/api/query")
    def query(body: dict = Body(...)) -> Any:  # noqa: B008
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            return JSONResponse(
                {"ok": False, "error": "provide a non-empty 'question'"}, status_code=400
            )
        answer = rag.query(question)
        payload = answer.to_dict()
        payload["ok"] = True
        return payload

    if _STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")

    return app


def serve(rag: GraphRAG, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch the graph explorer (requires the ``server`` extra)."""
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise SystemExit(
            "the graph explorer needs extra packages; install them with:\n"
            "    pip install 'cairn-rag[server]'"
        ) from exc

    app = create_app(rag)
    print(f"cairn graph explorer on http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
