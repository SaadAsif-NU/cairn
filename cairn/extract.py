"""Entity and relation extraction.

The default :class:`RuleBasedExtractor` needs no model and no API key: it finds
entities as maximal spans of capitalized words (with lowercase connectors like
"of" allowed inside, so "University of London" stays one entity), guesses a
coarse type from lexical cues, and infers a relation between entities that
co-occur in a sentence, labeling it with the meaningful words that sit between
them. It is heuristic, but deterministic and dependency free, which is what lets
cairn build a graph offline. The :class:`Extractor` interface is intentionally
tiny so an LLM-backed extractor can replace it later.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from cairn.document import Chunk
from cairn.graph import KnowledgeGraph
from cairn.text import STOPWORDS, tokenize

# Lowercase words allowed to sit *inside* a multi-word entity name. Words that
# separate entities (and, for) are deliberately excluded so "Ada and Babbage"
# stays two entities.
_CONNECTORS = "of|de|van|von|da|di|del|della|la|le|du|dos|das|bin|al"
_CAP = r"[A-Z][A-Za-z0-9.&'\-]*"
_ENTITY_RE = re.compile(rf"{_CAP}(?:\s+(?:(?:{_CONNECTORS})\s+)?{_CAP})*")

# Words that begin a sentence but are not entities on their own.
_DETERMINERS = frozenset({"the", "a", "an"})

#: Sentence-opening function words that can sit directly in front of a proper
#: noun ("Like Ada Lovelace", "After Turing") and get glued into its span. They
#: are never the start of a real entity name, so they are trimmed off the front.
_LEADING_TRIM = _DETERMINERS | frozenset(
    {
        "like",
        "after",
        "before",
        "since",
        "although",
        "though",
        "when",
        "while",
        "because",
        "there",
        "here",
        "then",
        "later",
        "meanwhile",
        "during",
    }
)
_SENTENCE_STARTERS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "it",
        "he",
        "she",
        "they",
        "in",
        "on",
        "at",
        "but",
        "and",
        "however",
        "there",
        "his",
        "her",
        "their",
        "its",
    }
)

_TYPE_CUES: dict[str, frozenset[str]] = {
    "ORG": frozenset(
        {
            "university",
            "institute",
            "college",
            "school",
            "company",
            "corporation",
            "inc",
            "ltd",
            "society",
            "association",
            "committee",
            "laboratory",
            "lab",
            "ministry",
            "department",
            "foundation",
            "group",
            "council",
            "academy",
        }
    ),
    "PLACE": frozenset(
        {
            "river",
            "mountain",
            "sea",
            "ocean",
            "city",
            "island",
            "lake",
            "valley",
            "county",
            "kingdom",
            "empire",
            "republic",
            "street",
            "avenue",
        }
    ),
    "WORK": frozenset(
        {
            "engine",
            "machine",
            "theorem",
            "algorithm",
            "language",
            "protocol",
            "method",
            "law",
            "principle",
            "equation",
            "notes",
            "paper",
            "book",
        }
    ),
}
_PERSON_TITLES = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "lord",
        "lady",
        "sir",
        "king",
        "queen",
        "professor",
        "count",
        "countess",
        "baron",
        "earl",
        "duke",
        "president",
        "captain",
    }
)


@dataclass(frozen=True)
class EntitySpan:
    """A detected entity mention with its character span in the source text."""

    surface: str
    type: str
    start: int
    end: int


@dataclass(frozen=True)
class RelationSpan:
    """A detected relation between two entity surface forms."""

    source: str
    target: str
    label: str


@dataclass(frozen=True)
class Extraction:
    """The entities and relations found in one passage of text."""

    entities: list[EntitySpan]
    relations: list[RelationSpan]


class Extractor(ABC):
    """Turns a passage of text into entities and relations."""

    @abstractmethod
    def extract(self, text: str) -> Extraction:
        """Extract entities and relations from ``text``."""


class RuleBasedExtractor(Extractor):
    """A deterministic, offline entity and relation extractor."""

    def __init__(self, max_pair_gap: int = 1) -> None:
        # Relations are drawn between entities at most this many positions apart
        # within a sentence (1 = only adjacent entities), keeping edges linear.
        self.max_pair_gap = max_pair_gap

    def extract(self, text: str) -> Extraction:
        entities: list[EntitySpan] = []
        relations: list[RelationSpan] = []
        for sent_text, sent_start in _split_sentences_with_offsets(text):
            spans = _find_entities(sent_text)
            for span in spans:
                entities.append(
                    EntitySpan(
                        surface=span.surface,
                        type=span.type,
                        start=span.start + sent_start,
                        end=span.end + sent_start,
                    )
                )
            relations.extend(_relations_in_sentence(sent_text, spans, self.max_pair_gap))
        return Extraction(entities=entities, relations=relations)


def build_graph(chunks: list[Chunk], extractor: Extractor | None = None) -> KnowledgeGraph:
    """Extract from every chunk and merge the results into one graph."""
    extractor = extractor or RuleBasedExtractor()
    graph = KnowledgeGraph()
    for chunk in chunks:
        extraction = extractor.extract(chunk.text)
        for entity in extraction.entities:
            graph.add_entity(entity.surface, entity.type, chunk_id=chunk.id)
        for relation in extraction.relations:
            graph.add_relation(relation.source, relation.target, relation.label, chunk_id=chunk.id)
    graph.resolve_aliases()  # fold lone surnames into their full-name entity
    return graph


# ----------------------------------------------------------------------
# entity detection
# ----------------------------------------------------------------------


def _find_entities(text: str) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    for match in _ENTITY_RE.finditer(text):
        surface = match.group(0)
        start = match.start()
        surface, start = _trim_leading(surface, start)
        trimmed = surface.rstrip(".,;:!?\"'")
        surface = trimmed or surface
        if not _is_entity(surface, start, text):
            continue
        spans.append(
            EntitySpan(
                surface=surface, type=_guess_type(surface), start=start, end=start + len(surface)
            )
        )
    return spans


def _trim_leading(surface: str, start: int) -> tuple[str, int]:
    """Strip leading determiners and sentence-opener words from a span."""
    parts = surface.split(" ", 1)
    while len(parts) == 2 and parts[0].lower() in _LEADING_TRIM:
        start += len(parts[0]) + 1
        surface = parts[1]
        parts = surface.split(" ", 1)
    return surface, start


def _is_entity(surface: str, start: int, text: str) -> bool:
    words = surface.split()
    if not words:
        return False
    if len(surface) < 2:
        return False
    if len(words) == 1:
        lowered = words[0].lower()
        # A lone capitalized word is only an entity if it is not a common
        # sentence-opening word or is clearly not sentence-initial.
        if lowered in _SENTENCE_STARTERS or lowered in STOPWORDS:
            return False
        if start == 0 and lowered == surface.lower():
            return False
    return True


def _guess_type(surface: str) -> str:
    words = [w.lower().strip(".,") for w in surface.split()]
    lead = words[0]
    if lead in _PERSON_TITLES:
        return "PERSON"
    for etype, cues in _TYPE_CUES.items():
        if any(w in cues for w in words):
            return etype
    # Two or three capitalized words with no cue read as a personal name.
    if 2 <= len(words) <= 3 and all(w.isalpha() for w in words):
        return "PERSON"
    return "ENTITY"


# ----------------------------------------------------------------------
# relation detection
# ----------------------------------------------------------------------


def _relations_in_sentence(text: str, spans: list[EntitySpan], max_gap: int) -> list[RelationSpan]:
    relations: list[RelationSpan] = []
    ordered = sorted(spans, key=lambda s: s.start)
    for i, left in enumerate(ordered):
        for right in ordered[i + 1 : i + 1 + max_gap]:
            between = text[left.end : right.start]
            label = _relation_label(between)
            relations.append(RelationSpan(source=left.surface, target=right.surface, label=label))
    return relations


def _relation_label(between: str) -> str:
    meaningful = [t for t in tokenize(between) if t not in STOPWORDS]
    if not meaningful:
        return "related to"
    return " ".join(meaningful[:3])


# ----------------------------------------------------------------------
# sentence splitting with offsets
# ----------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def _split_sentences_with_offsets(text: str) -> list[tuple[str, int]]:
    """Split into sentences, keeping each one's start offset in ``text``."""
    result: list[tuple[str, int]] = []
    pos = 0
    for piece in _SENT_SPLIT.split(text):
        if not piece:
            continue
        idx = text.find(piece, pos)
        if idx < 0:
            idx = pos
        result.append((piece, idx))
        pos = idx + len(piece)
    return result
