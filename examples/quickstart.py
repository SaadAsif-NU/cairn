"""A runnable tour of cairn: build a knowledge graph and query it.

    python examples/quickstart.py

Builds a graph from the bundled computing-history corpus, prints a few of the
most important entities (by PageRank), and answers a handful of questions,
showing the reasoning path the engine walked through the graph for each.
"""

from __future__ import annotations

from pathlib import Path

from cairn import Document, GraphRAG

CORPUS = Path(__file__).resolve().parents[1] / "data" / "computing"

QUESTIONS = [
    "How are Ada Lovelace and the Analytical Engine connected?",
    "How is John von Neumann related to Alan Turing?",
    "What is Grace Hopper known for?",
    "Who designed the Analytical Engine?",
]


def main() -> None:
    documents = [
        Document(id=path.stem, text=path.read_text(encoding="utf-8"))
        for path in sorted(CORPUS.glob("*.txt"))
    ]
    rag = GraphRAG.build(documents)

    stats = rag.stats()
    print(
        f"built a knowledge graph: {stats['entities']} entities, "
        f"{stats['relations']} relations, {stats['communities']} communities\n"
    )

    top = sorted(rag.graph.entities(), key=lambda e: rag.pagerank[e.key], reverse=True)[:5]
    print("most important entities (PageRank):")
    for entity in top:
        print(f"  {entity.name:<24} {rag.pagerank[entity.key]:.4f}  [{entity.type}]")
    print()

    for question in QUESTIONS:
        answer = rag.query(question)
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        if answer.path:
            print(f"   path: {' -> '.join(answer.path)}")
        print()


if __name__ == "__main__":
    main()
