"""The ``cairn`` command line.

Day 1 ships the library (build a knowledge graph from documents in Python). The
``build`` / ``ask`` / ``serve`` subcommands arrive with the query engine and the
graph explorer; for now the CLI reports the version and points at the library.
"""

from __future__ import annotations

import argparse
import sys

from cairn import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cairn",
        description="A GraphRAG knowledge engine: build a knowledge graph from documents.",
    )
    parser.add_argument("--version", action="version", version=f"cairn {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``cairn`` command."""
    build_parser().parse_args(argv)
    print(
        f"cairn {__version__}\n"
        "The query engine and graph explorer are on the way. For now, build a "
        "knowledge graph from Python:\n\n"
        "    from cairn import Document, chunk_document, build_graph\n"
        "    graph = build_graph(chunk_document(Document('id', text)))\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
