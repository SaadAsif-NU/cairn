# Architecture

cairn turns a corpus of documents into a queryable knowledge graph and answers
questions over it with a reasoning path. Every part is built from scratch on top
of NumPy: the graph, the graph algorithms, the retrieval, and the visualization.
This document walks the pipeline end to end.

## Overview

```
documents
   │  chunk (sentence-aware, overlapping)
   ▼
 chunks ──► extract (entities + relations, per chunk)
   │
   ▼
KnowledgeGraph  ──► coreference (fold surnames into full names)
   │
   ├── PageRank (importance)          algorithms.py
   ├── communities (greedy modularity)
   │
   ├── vector index  (hashing embeddings)   index.py
   └── keyword index (TF-IDF)
                     │
question ────────────┼──► seed entities (vector + keyword + name match)
                     │       │
                     │       ▼  expand k hops over the graph
                     │    subgraph ──► reasoning path (shortest path)
                     │       │
                     ▼       ▼
                  answer (extractive, or LLM) + citations + subgraph payload
```

## Ingestion

**Chunking** (`document.py`). Documents are split into sentences and grouped
into overlapping chunks of a bounded size. Overlap keeps a relation whose two
entities straddle a boundary from being lost.

**Extraction** (`extract.py`). The default extractor is rule-based and
deterministic, so it needs no model or key and always produces the same graph.
Entities are maximal capitalized spans, cleaned up: a leading determiner or
sentence-opener word is trimmed (`Like Ada Lovelace` becomes `Ada Lovelace`),
trailing punctuation is dropped, and lone sentence-initial stopwords are
rejected. Relations connect entity pairs that are adjacent in a sentence, with
the words between them (stopwords removed) as the label. An optional LLM
extractor can be substituted through the `Extractor` interface.

## The knowledge graph

`KnowledgeGraph` (`graph.py`) is append-and-merge: adding an entity or relation
that already exists accumulates its evidence (mention counts, source chunk ids,
and the surface forms seen) instead of duplicating it. The display name of an
entity is its most frequent surface form. A directed edge store and an
undirected adjacency index are kept side by side, so the graph algorithms get
O(1) neighbor lookups while relations keep their direction and label.

**Coreference.** After a graph is built, `resolve_aliases` folds a single-token
entity into a multi-token entity that begins or ends with that token
(`Turing` into `Alan Turing`), but only when exactly one such entity exists, so
an ambiguous token is left alone. `merge_entity` does the work: it moves
mentions, chunks, and aliases to the destination and repoints every incident
relation, dropping self-loops and summing duplicate edges.

## Graph algorithms

All in `algorithms.py`, implemented directly on the adjacency structure.

- **PageRank**: weighted power iteration with dangling-mass redistribution;
  the scores form a probability distribution over entities and measure
  importance. They drive node sizing in the explorer and rank retrieval results.
- **Shortest path**: breadth-first search with deterministic neighbor ordering.
  The reasoning path in an answer is the shortest path between its two most
  relevant entities; `path_relations` picks the strongest edge for each hop.
- **Communities**: the local-moving phase of greedy modularity (Louvain). This
  keeps, for example, two triangles joined by a single bridge as two
  communities, where naive label propagation would collapse them into one.
  Communities colour the graph in the explorer.

## Retrieval

`Retriever` (`retriever.py`) builds two indexes (`index.py`): a vector index
over hashing embeddings and a TF-IDF keyword index. Each entity is turned into a
small "document" from its aliases, type, and the labels and names around it, so
it can be matched by meaning and by term.

A query is answered in stages:

1. **Seed.** Score entities by vector similarity, normalized keyword score, and
   a direct name-token match, and take the top seeds.
2. **Expand.** Breadth-first to `k` hops from the seeds, ranking entities by
   `pagerank * 0.5^distance` so importance and proximity both count.
3. **Reasoning path.** The shortest path between the top two seeds (or the
   strongest neighbor of a single seed) becomes the explained connection.
4. **Evidence.** The chunks attached to the subgraph are re-ranked by vector
   similarity to the question and returned as citations.

## Answering

`GraphRAG.query` (`engine.py`) assembles the retrieval into an `Answer`. The
default answer is **extractive and offline**: the single sentence across the
evidence chunks that mentions the most of the reasoning-path entities, followed
by the narrated path (`A -[rel]-> B`). Passing an `answerer` swaps in an LLM to
write the prose while keeping the exact same graph-grounded evidence and path;
`llm.py` provides an OpenAI-compatible answerer over stdlib `urllib`, with an
offline fallback when no key is set.

Every answer also carries a `subgraph` payload (nodes with PageRank score,
community, and seed/on-path flags; edges with on-path flags; the path itself).
That payload is exactly what the web explorer renders.

## Visualization

The explorer (`server/`) is a FastAPI app over a built engine plus a
single-page frontend. The force-directed layout is hand-rolled on a canvas to
match the from-scratch spirit of the engine: all-pairs repulsion, spring
attraction along edges, and gravity to the center, integrated each frame with
velocity damping and a cooling schedule. A question highlights the retrieved
subgraph and animates the reasoning path returned by the engine.

## Determinism

The extractor is rule-based, the embeddings use a fixed FNV-1a hash rather than
Python's salted `hash`, and every ranking breaks ties by a stable key. The same
corpus always produces the same graph, the same vectors, and the same answers.
