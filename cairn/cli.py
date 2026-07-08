"""The ``cairn`` command line: build a knowledge graph, ask it questions, serve it.

    cairn build --docs data/computing --out graph/    build a graph and save it
    cairn ask "How are Lovelace and Babbage connected?"  answer from a graph
    cairn serve                                        launch the graph explorer

``build`` ingests one or more text files (or directories of ``.txt`` files) into
a knowledge graph and writes it to a directory. ``ask`` and ``serve`` load that
directory, or fall back to a small bundled corpus on the history of computing so
there is always something to explore.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cairn import Document, GraphRAG, __version__

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "computing"

_FALLBACK_CORPUS = [
    "Ada Lovelace was a mathematician who worked with Charles Babbage on the "
    "Analytical Engine. She wrote the first algorithm intended for the Analytical Engine.",
    "Charles Babbage designed the Analytical Engine, a mechanical general purpose "
    "computer. Ada Lovelace wrote the notes that made the machine famous.",
    "Alan Turing described the Turing machine and founded the theory of computation. "
    "He admired the work of Charles Babbage and Ada Lovelace.",
]


def load_documents(paths: list[str]) -> list[Document]:
    """Read documents from files or directories of ``.txt`` files."""
    documents: list[Document] = []
    for raw in paths:
        path = Path(raw)
        files = sorted(path.glob("*.txt")) if path.is_dir() else [path]
        for file in files:
            documents.append(Document(id=file.stem, text=file.read_text(encoding="utf-8")))
    return documents


def default_engine(docs: list[str] | None = None, graph_dir: str | None = None) -> GraphRAG:
    """Build or load the engine the CLI should use.

    Priority: an explicit ``graph_dir`` to load, then ``docs`` to build from,
    then the bundled computing-history corpus, then a tiny inline fallback so the
    command always has something to show.
    """
    if graph_dir:
        return GraphRAG.load(graph_dir)
    if docs:
        return GraphRAG.build(load_documents(docs))
    if _DATA_DIR.is_dir():
        return GraphRAG.build(load_documents([str(_DATA_DIR)]))
    return GraphRAG.from_texts(_FALLBACK_CORPUS)


# ----------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------


def _cmd_build(args: argparse.Namespace) -> int:
    documents = load_documents(args.docs)
    if not documents:
        print("no documents found", file=sys.stderr)
        return 1
    rag = GraphRAG.build(documents)
    rag.save(args.out)
    stats = rag.stats()
    print(
        f"built knowledge graph from {len(documents)} documents: "
        f"{stats['entities']} entities, {stats['relations']} relations, "
        f"{stats['communities']} communities"
    )
    print(f"saved to {args.out}/")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    rag = default_engine(docs=args.docs, graph_dir=args.graph)
    answerer = None
    if args.llm:
        from cairn.llm import build_answerer

        answerer = build_answerer()
        if answerer is None:
            print(
                "no LLM key configured (set GEMINI_API_KEY or OPENAI_API_KEY); answering offline",
                file=sys.stderr,
            )
    answer = rag.query(args.question, answerer=answerer)

    print(answer.text)
    if answer.path:
        print(f"\nreasoning path: {' -> '.join(answer.path)}")
    if answer.citations:
        print("\nsources:")
        for citation in answer.citations[: args.sources]:
            print(f"  - {_ellipsize(citation, 160)}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        from cairn.server import serve
    except ImportError:
        print(
            "the graph explorer needs extra packages; install them with:\n"
            "    pip install 'cairn-rag[server]'",
            file=sys.stderr,
        )
        return 1
    rag = default_engine(docs=args.docs, graph_dir=args.graph)
    serve(rag, host=args.host, port=args.port)
    return 0


def _ellipsize(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cairn",
        description="A GraphRAG knowledge engine: build a knowledge graph and query it.",
    )
    parser.add_argument("--version", action="version", version=f"cairn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build a knowledge graph from documents")
    build.add_argument("--docs", nargs="+", required=True, help="text files or directories")
    build.add_argument("--out", required=True, help="output directory for the graph bundle")
    build.set_defaults(func=_cmd_build)

    ask = sub.add_parser("ask", help="answer a question over a knowledge graph")
    ask.add_argument("question", help="the question to answer")
    ask.add_argument("--graph", help="a graph directory written by 'cairn build'")
    ask.add_argument("--docs", nargs="+", help="build from these documents instead")
    ask.add_argument("--llm", action="store_true", help="use an LLM to write the answer")
    ask.add_argument("--sources", type=int, default=2, help="how many source snippets to show")
    ask.set_defaults(func=_cmd_ask)

    serve = sub.add_parser("serve", help="launch the interactive graph explorer")
    serve.add_argument("--graph", help="a graph directory written by 'cairn build'")
    serve.add_argument("--docs", nargs="+", help="build from these documents instead")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``cairn`` command."""
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
