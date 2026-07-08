"""A knowledge graph, built from scratch (no networkx).

Nodes are :class:`Entity` objects keyed by a normalized name; edges are typed,
weighted :class:`Relation` objects. The graph is append-and-merge: adding an
entity or relation that already exists accumulates its evidence (mention counts,
source chunks, surface-form aliases) rather than duplicating it. An undirected
adjacency index is maintained alongside the directed edges so traversal and the
Day 2 graph algorithms stay O(1) per neighbor lookup.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cairn.text import normalize_key

#: Default entity type when nothing more specific is known.
GENERIC_TYPE = "ENTITY"
_SPECIFIC_OVER_GENERIC = frozenset({GENERIC_TYPE, "CONCEPT"})


def _is_prefix_or_suffix(short: list[str], long: list[str]) -> bool:
    """Whether ``short`` is a leading or trailing run of tokens of ``long``."""
    n = len(short)
    return short == long[:n] or short == long[-n:]


@dataclass
class Entity:
    """A graph node: a named thing mentioned in the corpus."""

    key: str
    name: str
    type: str = GENERIC_TYPE
    mentions: int = 0
    chunk_ids: set[str] = field(default_factory=set)
    alias_counts: Counter[str] = field(default_factory=Counter)

    def register_alias(self, surface: str, count: int) -> None:
        self.alias_counts[surface] += count
        # The display name is the most frequently seen surface form.
        self.name = self.alias_counts.most_common(1)[0][0]


@dataclass
class Relation:
    """A directed, typed, weighted edge between two entities."""

    source: str
    target: str
    label: str
    weight: int = 0
    chunk_ids: set[str] = field(default_factory=set)


class KnowledgeGraph:
    """An in-memory, mergeable knowledge graph."""

    def __init__(self) -> None:
        self._entities: dict[str, Entity] = {}
        self._relations: dict[tuple[str, str, str], Relation] = {}
        self._adjacency: dict[str, set[str]] = {}

    # -- entities -------------------------------------------------------

    def add_entity(
        self,
        name: str,
        type: str = GENERIC_TYPE,
        chunk_id: str | None = None,
        count: int = 1,
    ) -> str:
        """Add or merge an entity by surface form; returns its canonical key."""
        key = normalize_key(name)
        if not key:
            raise ValueError("entity name must not be empty")
        entity = self._entities.get(key)
        if entity is None:
            entity = Entity(key=key, name=name.strip(), type=type)
            self._entities[key] = entity
            self._adjacency[key] = set()
        entity.mentions += count
        entity.register_alias(name.strip(), count)
        if type != GENERIC_TYPE and entity.type in _SPECIFIC_OVER_GENERIC:
            entity.type = type  # upgrade a generic type to a specific one
        if chunk_id is not None:
            entity.chunk_ids.add(chunk_id)
        return key

    def get_entity(self, key: str) -> Entity:
        return self._entities[key]

    def has_entity(self, key: str) -> bool:
        return key in self._entities

    def entities(self) -> list[Entity]:
        return list(self._entities.values())

    @property
    def num_entities(self) -> int:
        return len(self._entities)

    # -- relations ------------------------------------------------------

    def add_relation(
        self,
        source: str,
        target: str,
        label: str,
        chunk_id: str | None = None,
        weight: int = 1,
    ) -> None:
        """Add or merge a relation. Endpoints are created if they do not exist."""
        source_key = self.add_entity(source, chunk_id=chunk_id, count=0)
        target_key = self.add_entity(target, chunk_id=chunk_id, count=0)
        if source_key == target_key:
            return  # skip self-loops; they carry no relational information
        edge_key = (source_key, target_key, label)
        relation = self._relations.get(edge_key)
        if relation is None:
            relation = Relation(source=source_key, target=target_key, label=label)
            self._relations[edge_key] = relation
        relation.weight += weight
        if chunk_id is not None:
            relation.chunk_ids.add(chunk_id)
        self._adjacency[source_key].add(target_key)
        self._adjacency[target_key].add(source_key)

    def relations(self) -> list[Relation]:
        return list(self._relations.values())

    @property
    def num_relations(self) -> int:
        return len(self._relations)

    # -- traversal ------------------------------------------------------

    def neighbors(self, key: str) -> set[str]:
        """Undirected neighbors of an entity (edge direction ignored)."""
        return self._adjacency.get(key, set())

    def degree(self, key: str) -> int:
        return len(self._adjacency.get(key, set()))

    def relations_of(self, key: str) -> list[Relation]:
        """All relations incident to ``key``, in either direction."""
        return [r for r in self._relations.values() if r.source == key or r.target == key]

    def relations_between(self, a: str, b: str) -> list[Relation]:
        """All relations directly connecting ``a`` and ``b`` (either direction)."""
        return [
            r
            for r in self._relations.values()
            if (r.source == a and r.target == b) or (r.source == b and r.target == a)
        ]

    # -- coreference ----------------------------------------------------

    def merge_entity(self, src_key: str, dst_key: str, prefer_name: str | None = None) -> None:
        """Fold entity ``src_key`` into ``dst_key``, moving all its evidence.

        Mentions, source chunks, and aliases transfer to the destination; every
        relation touching the source is repointed (self-loops dropped, duplicate
        edges merged by summing weight). ``prefer_name`` pins the display name so
        a merge into "Alan Turing" is not renamed by a more frequent "Turing".
        """
        if src_key == dst_key or src_key not in self._entities or dst_key not in self._entities:
            return
        src = self._entities[src_key]
        dst = self._entities[dst_key]

        dst.mentions += src.mentions
        dst.chunk_ids |= src.chunk_ids
        for surface, count in src.alias_counts.items():
            dst.register_alias(surface, count)
        if src.type != GENERIC_TYPE and dst.type in _SPECIFIC_OVER_GENERIC:
            dst.type = src.type
        if prefer_name is not None:
            dst.name = prefer_name

        remapped: dict[tuple[str, str, str], Relation] = {}
        for (source, target, label), relation in self._relations.items():
            new_source = dst_key if source == src_key else source
            new_target = dst_key if target == src_key else target
            if new_source == new_target:
                continue  # self-loop after the merge
            edge_key = (new_source, new_target, label)
            existing = remapped.get(edge_key)
            if existing is None:
                remapped[edge_key] = Relation(
                    source=new_source,
                    target=new_target,
                    label=label,
                    weight=relation.weight,
                    chunk_ids=set(relation.chunk_ids),
                )
            else:
                existing.weight += relation.weight
                existing.chunk_ids |= relation.chunk_ids
        self._relations = remapped

        del self._entities[src_key]
        self._adjacency = {key: set() for key in self._entities}
        for source, target, _label in self._relations:
            self._adjacency[source].add(target)
            self._adjacency[target].add(source)

    def resolve_aliases(self) -> int:
        """Merge partial names into the fuller name they abbreviate.

        A short name folds into a longer entity whose tokens it is a prefix or
        suffix of ("Turing" and "von Neumann" both into "John von Neumann"), but
        only when exactly one such entity exists, so an ambiguous fragment is
        left untouched. The pass repeats to a fixpoint, so a chain resolves in
        one call ("von Neumann" merges first, then "Neumann" is unambiguous).
        Overlong candidate spans (more than four tokens) are treated as
        extraction noise and never used as merge targets. Returns the total
        number of merges made.
        """
        total = 0
        while True:
            merged = self._resolve_pass()
            total += merged
            if merged == 0:
                return total

    def _resolve_pass(self) -> int:
        merged = 0
        for entity in list(self._entities.values()):
            if entity.key not in self._entities:  # already merged away this pass
                continue
            short = entity.key.split()
            candidates = [
                other
                for other in self._entities.values()
                if other.key != entity.key
                and other.key in self._entities
                and len(short) < len(other.key.split()) <= 4
                and _is_prefix_or_suffix(short, other.key.split())
            ]
            if len(candidates) == 1:
                self.merge_entity(entity.key, candidates[0].key, prefer_name=candidates[0].name)
                merged += 1
        return merged

    # -- serialization --------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """A JSON-serializable snapshot (used for save/load and the UI)."""
        return {
            "entities": [
                {
                    "key": e.key,
                    "name": e.name,
                    "type": e.type,
                    "mentions": e.mentions,
                    "chunk_ids": sorted(e.chunk_ids),
                    "aliases": dict(e.alias_counts),
                }
                for e in self._entities.values()
            ],
            "relations": [
                {
                    "source": r.source,
                    "target": r.target,
                    "label": r.label,
                    "weight": r.weight,
                    "chunk_ids": sorted(r.chunk_ids),
                }
                for r in self._relations.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnowledgeGraph:
        graph = cls()
        for raw in data.get("entities", []):
            entity = Entity(
                key=raw["key"],
                name=raw["name"],
                type=raw.get("type", GENERIC_TYPE),
                mentions=raw.get("mentions", 0),
                chunk_ids=set(raw.get("chunk_ids", [])),
                alias_counts=Counter(raw.get("aliases", {})),
            )
            graph._entities[entity.key] = entity
            graph._adjacency[entity.key] = set()
        for raw in data.get("relations", []):
            source, target, label = raw["source"], raw["target"], raw["label"]
            relation = Relation(
                source=source,
                target=target,
                label=label,
                weight=raw.get("weight", 1),
                chunk_ids=set(raw.get("chunk_ids", [])),
            )
            graph._relations[(source, target, label)] = relation
            graph._adjacency.setdefault(source, set()).add(target)
            graph._adjacency.setdefault(target, set()).add(source)
        return graph

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeGraph:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:
        return f"KnowledgeGraph(entities={self.num_entities}, relations={self.num_relations})"
