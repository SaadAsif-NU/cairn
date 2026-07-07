"""Hybrid graph + vector retrieval.

Given a question, the retriever:

1. **Seeds** the search by finding the entities the question is about, combining
   vector similarity, TF-IDF keyword overlap, and direct name matches.
2. **Expands** outward over the graph a couple of hops, ranking the neighborhood
   by PageRank and proximity to the seeds, to assemble a focused subgraph.
3. Gathers the **evidence chunks** those entities and relations came from,
   ranked by similarity to the question.
4. Traces a **reasoning path**: the shortest chain of relations connecting the
   two strongest seeds, which is what makes a GraphRAG answer explainable.

The result is a structured :class:`Retrieval` that the engine turns into an
answer and the UI turns into a highlighted subgraph.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from cairn.algorithms import path_relations, shortest_path
from cairn.graph import KnowledgeGraph, Relation
from cairn.index import KeywordIndex, VectorIndex
from cairn.text import tokenize


@dataclass
class Retrieval:
    """Everything retrieval found for one question."""

    question: str
    seeds: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    chunks: list[tuple[str, float]] = field(default_factory=list)
    reasoning_path: list[str] = field(default_factory=list)
    reasoning_relations: list[Relation] = field(default_factory=list)


class Retriever:
    """Combines the graph, its indexes, and PageRank into query answers."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        chunk_texts: dict[str, str],
        pagerank: dict[str, float],
    ) -> None:
        self.graph = graph
        self.chunk_texts = chunk_texts
        self.pagerank = pagerank
        self._entity_vectors = VectorIndex()
        self._entity_keywords = KeywordIndex()
        self._chunk_vectors = VectorIndex()
        self._build_indexes()

    def _build_indexes(self) -> None:
        entity_docs = [(e.key, self._entity_document(e.key)) for e in self.graph.entities()]
        self._entity_vectors.build(entity_docs)
        self._entity_keywords.build(entity_docs)
        self._chunk_vectors.build(list(self.chunk_texts.items()))

    def _entity_document(self, key: str) -> str:
        """A searchable description of an entity: its names plus its context."""
        entity = self.graph.get_entity(key)
        parts = list(entity.alias_counts) + [entity.type]
        for relation in self.graph.relations_of(key):
            parts.append(relation.label)
            other = relation.target if relation.source == key else relation.source
            if self.graph.has_entity(other):
                parts.append(self.graph.get_entity(other).name)
        return " ".join(parts)

    # -- retrieval ------------------------------------------------------

    def retrieve(
        self,
        question: str,
        seed_count: int = 4,
        max_entities: int = 15,
        hops: int = 2,
        chunk_count: int = 5,
    ) -> Retrieval:
        seeds = self._seed_entities(question, seed_count)
        if not seeds:
            return Retrieval(question=question)

        chosen, _ = self._expand(seeds, hops, max_entities)
        relations = [r for r in self.graph.relations() if r.source in chosen and r.target in chosen]
        path, path_rels = self._reasoning_path(seeds)
        chunks = self._evidence_chunks(question, chosen, relations, chunk_count)

        ranked_entities = sorted(chosen, key=lambda k: (-self.pagerank.get(k, 0.0), k))
        return Retrieval(
            question=question,
            seeds=seeds,
            entities=ranked_entities,
            relations=relations,
            chunks=chunks,
            reasoning_path=path,
            reasoning_relations=path_rels,
        )

    def _seed_entities(self, question: str, seed_count: int) -> list[str]:
        scores: dict[str, float] = {}
        for key, score in self._entity_vectors.search(question, seed_count * 2):
            scores[key] = scores.get(key, 0.0) + score
        for key, score in _normalize(self._entity_keywords.search(question, seed_count * 2)):
            scores[key] = scores.get(key, 0.0) + score
        # A direct name match is the strongest possible signal.
        question_tokens = set(tokenize(question))
        for entity in self.graph.entities():
            name_tokens = set(tokenize(entity.name))
            if name_tokens and name_tokens <= question_tokens:
                scores[entity.key] = scores.get(entity.key, 0.0) + 2.0
        ranked = sorted(scores, key=lambda k: (-scores[k], k))
        return ranked[:seed_count]

    def _expand(
        self, seeds: list[str], hops: int, max_entities: int
    ) -> tuple[set[str], dict[str, int]]:
        distance = dict.fromkeys(seeds, 0)
        frontier: deque[str] = deque(seeds)
        while frontier:
            node = frontier.popleft()
            if distance[node] >= hops:
                continue
            for neighbor in self.graph.neighbors(node):
                if neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    frontier.append(neighbor)

        def score(node: str) -> float:
            # Central and seed-adjacent entities rank highest.
            return self.pagerank.get(node, 0.0) * (0.5 ** distance[node])

        chosen = set(seeds)
        for node in sorted(distance, key=lambda n: (-score(n), n)):
            if len(chosen) >= max_entities:
                break
            chosen.add(node)
        return chosen, distance

    def _reasoning_path(self, seeds: list[str]) -> tuple[list[str], list[Relation]]:
        if len(seeds) >= 2:
            path = shortest_path(self.graph, seeds[0], seeds[1])
            if path and len(path) > 1:
                return path, path_relations(self.graph, path)
        # One seed (or disconnected pair): step to its strongest neighbor.
        head = seeds[0]
        incident = self.graph.relations_of(head)
        if incident:
            best = max(incident, key=lambda r: r.weight)
            other = best.target if best.source == head else best.source
            return [head, other], [best]
        return [head], []

    def _evidence_chunks(
        self,
        question: str,
        entities: set[str],
        relations: list[Relation],
        chunk_count: int,
    ) -> list[tuple[str, float]]:
        candidate_ids: set[str] = set()
        for key in entities:
            candidate_ids |= self.graph.get_entity(key).chunk_ids
        for relation in relations:
            candidate_ids |= relation.chunk_ids

        ranked = self._chunk_vectors.search(question, max(chunk_count * 3, 10))
        scored = [(cid, score) for cid, score in ranked if cid in candidate_ids]
        if not scored:
            scored = ranked  # fall back to global similarity when links are sparse
        return scored[:chunk_count]


def _normalize(results: list[tuple[str, float]]) -> list[tuple[str, float]]:
    if not results:
        return []
    top = max(score for _, score in results) or 1.0
    return [(key, score / top) for key, score in results]
