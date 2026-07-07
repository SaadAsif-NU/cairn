# cairn

**A GraphRAG knowledge engine, built from scratch.** Point cairn at a pile of
documents and it builds a **knowledge graph** out of them: it finds the entities,
connects them with the relations it reads in the text, and (from Day 2) answers
questions by walking that graph, returning not just an answer but the **reasoning
path** it followed. Pure Python and NumPy. No graph database, no external NLP
model, no API key required.

[![CI](https://github.com/SaadAsif-NU/cairn/actions/workflows/ci.yml/badge.svg)](https://github.com/SaadAsif-NU/cairn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/SaadAsif-NU/cairn)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## The idea

Classic RAG embeds your documents and retrieves the chunks nearest to a
question. That works until the answer is not in any single chunk, but spread
across several and connected by relationships: *"how are Ada Lovelace and the
Analytical Engine related?"* GraphRAG answers those by first turning the corpus
into a graph of entities and relations, then retrieving over the **structure**,
not just the text.

A cairn is a stack of stones that marks a trail through unfamiliar terrain. This
one marks the landmarks (entities) and the paths between them (relations) in a
body of text, so you can navigate and reason over it:

```
        (Ada Lovelace) ---- worked with ----> (Charles Babbage)
              |                                       |
           wrote                                   designed
              v                                       v
        (first algorithm)                    (Analytical Engine)
```

Everything that builds and queries that graph lives in this repo, small enough
to read and strict enough to trust. Where a production stack would reach for
spaCy, networkx, and a vector database, cairn implements the piece itself:

| The job | What you would normally import | What cairn implements instead |
|---|---|---|
| Entity + relation extraction | spaCy / an LLM | `extract.py`: a rule-based, offline extractor |
| The graph + algorithms | networkx | `graph.py`: a mergeable knowledge graph (algorithms Day 2) |
| Embeddings | sentence-transformers | `embedding.py`: a hashing vectorizer |
| Retrieval | a vector database | graph + vector hybrid retrieval (Day 2) |

## Offline first

Like a good demo should, cairn runs with **no API key and no network**. The
default extractor is a deterministic, rule-based reader: it finds entities as
capitalized spans (keeping "University of London" whole while splitting "Ada and
Babbage" apart), types them from lexical cues, and labels a relation between
entities that co-occur in a sentence using the words between them. It is
heuristic, not magic, but it is reproducible and dependency free. An optional
LLM-backed extractor (for sharper entities and relations) plugs into the same
`Extractor` interface later, exactly as the model providers do.

## Quickstart

```bash
git clone https://github.com/SaadAsif-NU/cairn.git
cd cairn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Turn text into a knowledge graph:

```python
from cairn import Document, chunk_document, build_graph

doc = Document(
    id="ada",
    title="Ada Lovelace",
    text=(
        "Ada Lovelace was an English mathematician. "
        "She worked with Charles Babbage on the Analytical Engine. "
        "Charles Babbage designed the Analytical Engine in London."
    ),
)

graph = build_graph(chunk_document(doc))
print(graph)  # KnowledgeGraph(entities=5, relations=4)

for relation in graph.relations():
    source = graph.get_entity(relation.source).name
    target = graph.get_entity(relation.target).name
    print(f"{source} --[{relation.label}]--> {target}")
# Charles Babbage --[designed]--> Analytical Engine
# ...
```

The graph is a plain, inspectable object: `graph.neighbors(key)`,
`graph.relations_of(key)`, `graph.degree(key)`, and `graph.save("g.json")` /
`KnowledgeGraph.load("g.json")` for the round trip.

## Design notes

- **Merge, do not duplicate.** Adding an entity or relation that already exists
  accumulates its evidence: mention counts, the chunks it came from, and the
  surface forms seen (the display name is simply the most frequent one). Build
  the graph from a thousand chunks and each real-world thing is still one node.
- **Evidence is kept.** Every entity and relation remembers the chunk ids it was
  extracted from, so a retrieved fact can always be traced back to its source
  text. Retrieval and answering (Day 2) lean on this.
- **Deterministic throughout.** The extractor is rule-based and the embeddings
  use a fixed FNV-1a hash rather than Python's salted `hash`, so the same corpus
  always produces the same graph and the same vectors.

## Roadmap

- [x] **Documents and chunking**: sentence-aware, overlapping chunks
- [x] **Knowledge graph**: from-scratch mergeable graph with typed, weighted, evidence-carrying edges and JSON persistence
- [x] **Offline extraction**: rule-based entity and relation extractor, no model or key required
- [x] **Embeddings**: a deterministic hashing vectorizer with cosine similarity
- [ ] **Graph algorithms**: PageRank, shortest-path reasoning, community detection (all from scratch)
- [ ] **Hybrid retrieval**: seed entities by vector + keyword, expand over the graph, answer with a reasoning path
- [ ] **Optional LLM layer**: sharper extraction and generated answers, offline fallback preserved
- [ ] **Graph explorer**: an interactive, force-directed web UI that highlights the retrieved subgraph and animates the reasoning path

## Project layout

```
cairn/
  text.py         # tokenizer, sentence splitter, stable hash, stopwords
  document.py     # Document, Chunk, sentence-aware chunking
  embedding.py    # hashing vectorizer + cosine similarity
  graph.py        # KnowledgeGraph: entities, relations, adjacency, save/load
  extract.py      # Extractor interface + offline rule-based extractor
tests/            # unit tests for every module
data/             # sample corpus (added with the query engine)
```

## License

MIT
