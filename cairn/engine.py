"""The GraphRAG engine: the one object most users need.

:meth:`GraphRAG.build` runs the whole ingestion pipeline (chunk, extract, index,
score) and :meth:`GraphRAG.query` answers a question over the result. An answer
is not just text: it carries the **reasoning path** through the graph, the
evidence chunks it drew on, and a subgraph payload for visualization. Answering
is extractive and offline by default; pass an ``answerer`` to have an LLM write
the prose while keeping the same graph-grounded evidence.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cairn.algorithms import communities, pagerank
from cairn.document import Document, chunk_documents
from cairn.extract import Extractor, build_graph
from cairn.graph import KnowledgeGraph
from cairn.retriever import Retrieval, Retriever
from cairn.text import sentences

#: An answerer takes the question and an assembled context, and returns prose.
Answerer = Callable[[str, str], str]


@dataclass
class Answer:
    """A graph-grounded answer to a question."""

    question: str
    text: str
    reasoning: str
    path: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    subgraph: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "reasoning": self.reasoning,
            "path": self.path,
            "citations": self.citations,
            "subgraph": self.subgraph,
        }


class GraphRAG:
    """A knowledge graph plus everything needed to query it."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        chunk_texts: dict[str, str],
    ) -> None:
        self.graph = graph
        self.chunk_texts = chunk_texts
        self.pagerank = pagerank(graph)
        self.communities = communities(graph)
        self.retriever = Retriever(graph, chunk_texts, self.pagerank)

    # -- construction ---------------------------------------------------

    @classmethod
    def build(
        cls,
        documents: list[Document],
        extractor: Extractor | None = None,
        max_chars: int = 800,
        overlap_sentences: int = 1,
    ) -> GraphRAG:
        """Build an engine from documents: chunk, extract, index, and score."""
        chunks = chunk_documents(
            documents, max_chars=max_chars, overlap_sentences=overlap_sentences
        )
        graph = build_graph(chunks, extractor)
        chunk_texts = {chunk.id: chunk.text for chunk in chunks}
        return cls(graph, chunk_texts)

    @classmethod
    def from_texts(cls, texts: list[str], **kwargs: Any) -> GraphRAG:
        """Convenience builder from raw strings (ids assigned by position)."""
        documents = [Document(id=f"doc{i}", text=text) for i, text in enumerate(texts)]
        return cls.build(documents, **kwargs)

    # -- persistence ----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the graph and its chunk texts to a directory.

        PageRank and communities are cheap and deterministic, so they are
        recomputed on load rather than stored.
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        self.graph.save(directory / "graph.json")
        (directory / "chunks.json").write_text(
            json.dumps(self.chunk_texts, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> GraphRAG:
        """Load an engine previously written by :meth:`save`."""
        directory = Path(path)
        graph = KnowledgeGraph.load(directory / "graph.json")
        chunk_texts = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        return cls(graph, chunk_texts)

    # -- querying -------------------------------------------------------

    def query(self, question: str, answerer: Answerer | None = None, **kwargs: Any) -> Answer:
        """Answer a question over the graph."""
        retrieval = self.retriever.retrieve(question, **kwargs)
        reasoning = self._narrate(retrieval)
        citations = [
            self.chunk_texts[cid] for cid, _ in retrieval.chunks if cid in self.chunk_texts
        ]

        if answerer is not None:
            text = answerer(question, self._context(retrieval, reasoning, citations))
        else:
            text = self._extractive_answer(retrieval, reasoning, citations)

        return Answer(
            question=question,
            text=text,
            reasoning=reasoning,
            path=self._path_names(retrieval),
            citations=citations,
            subgraph=self.subgraph_payload(retrieval),
        )

    # -- answer composition ---------------------------------------------

    def _narrate(self, retrieval: Retrieval) -> str:
        """Render the reasoning path as 'A -[rel]-> B -[rel]-> C'."""
        if not retrieval.reasoning_path:
            return ""
        names = [self._name(k) for k in retrieval.reasoning_path]
        if len(names) == 1:
            return names[0]
        parts = [names[0]]
        for relation, name in zip(retrieval.reasoning_relations, names[1:], strict=False):
            parts.append(f"-[{relation.label}]-> {name}")
        return " ".join(parts)

    def _extractive_answer(self, retrieval: Retrieval, reasoning: str, citations: list[str]) -> str:
        """An offline answer: the best supporting sentence plus the path.

        The chosen sentence is the one, across all evidence chunks, that mentions
        the most of the question's key entities (seeds and path), so a two-entity
        question tends to surface the sentence connecting them.
        """
        # Prefer the entities on the reasoning path (the actual connection being
        # explained); fall back to the seeds when there is no path.
        path_names = {self._name(k).lower() for k in retrieval.reasoning_path}
        key_names = path_names or {self._name(s).lower() for s in retrieval.seeds}
        best_sentence = ""
        best_coverage = 0
        for citation in citations:
            for sentence in sentences(citation):
                lowered = sentence.lower()
                coverage = sum(1 for name in key_names if name in lowered)
                if coverage > best_coverage:
                    best_coverage = coverage
                    best_sentence = sentence

        if best_sentence and reasoning:
            return f"{best_sentence} (Reasoning path: {reasoning})"
        if best_sentence:
            return best_sentence
        if reasoning:
            return f"Reasoning path: {reasoning}"
        return "No relevant information was found in the knowledge graph."

    def _context(self, retrieval: Retrieval, reasoning: str, citations: list[str]) -> str:
        """Assemble the grounded context handed to an LLM answerer."""
        lines = []
        if reasoning:
            lines.append(f"Reasoning path: {reasoning}")
        if citations:
            lines.append("Sources:")
            lines.extend(f"- {c}" for c in citations)
        return "\n".join(lines)

    # -- visualization payload ------------------------------------------

    def subgraph_payload(self, retrieval: Retrieval) -> dict[str, Any]:
        """A JSON-friendly subgraph for the graph explorer UI."""
        seeds = set(retrieval.seeds)
        on_path = set(retrieval.reasoning_path)
        nodes = []
        for key in retrieval.entities:
            entity = self.graph.get_entity(key)
            nodes.append(
                {
                    "id": key,
                    "name": entity.name,
                    "type": entity.type,
                    "score": round(self.pagerank.get(key, 0.0), 6),
                    "community": self.communities.get(key, 0),
                    "mentions": entity.mentions,
                    "seed": key in seeds,
                    "on_path": key in on_path,
                }
            )
        path_pairs = set(zip(retrieval.reasoning_path, retrieval.reasoning_path[1:], strict=False))
        edges = []
        for relation in retrieval.relations:
            edges.append(
                {
                    "source": relation.source,
                    "target": relation.target,
                    "label": relation.label,
                    "weight": relation.weight,
                    "on_path": (relation.source, relation.target) in path_pairs
                    or (relation.target, relation.source) in path_pairs,
                }
            )
        return {"nodes": nodes, "edges": edges, "path": list(retrieval.reasoning_path)}

    def graph_payload(self, max_nodes: int | None = None) -> dict[str, Any]:
        """The whole graph as nodes and edges for the explorer's first render.

        Nodes carry their PageRank score and community so the UI can size and
        colour them. When ``max_nodes`` is set, only the highest-ranked entities
        (and edges between them) are kept, so a large corpus still renders.
        """
        ranked = sorted(
            self.graph.entities(), key=lambda e: self.pagerank.get(e.key, 0.0), reverse=True
        )
        if max_nodes is not None:
            ranked = ranked[:max_nodes]
        keep = {entity.key for entity in ranked}
        nodes = [
            {
                "id": entity.key,
                "name": entity.name,
                "type": entity.type,
                "score": round(self.pagerank.get(entity.key, 0.0), 6),
                "community": self.communities.get(entity.key, 0),
                "mentions": entity.mentions,
            }
            for entity in ranked
        ]
        edges = [
            {
                "source": relation.source,
                "target": relation.target,
                "label": relation.label,
                "weight": relation.weight,
            }
            for relation in self.graph.relations()
            if relation.source in keep and relation.target in keep
        ]
        return {"nodes": nodes, "edges": edges}

    def stats(self) -> dict[str, Any]:
        """Corpus and graph counts for an info panel."""
        return {
            "entities": self.graph.num_entities,
            "relations": self.graph.num_relations,
            "chunks": len(self.chunk_texts),
            "communities": len(set(self.communities.values())),
        }

    # -- helpers --------------------------------------------------------

    def _name(self, key: str) -> str:
        return self.graph.get_entity(key).name if self.graph.has_entity(key) else key

    def _path_names(self, retrieval: Retrieval) -> list[str]:
        return [self._name(k) for k in retrieval.reasoning_path]
