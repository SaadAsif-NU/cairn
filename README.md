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

Install it once:

```bash
git clone https://github.com/SaadAsif-NU/cairn.git
cd cairn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Explore it in your browser (easiest)

Launch the graph explorer, then open the link it prints:

```bash
cairn serve
```

```
cairn graph explorer on http://127.0.0.1:8000  (Ctrl+C to stop)
```

Open **http://127.0.0.1:8000**. A knowledge graph built from a bundled corpus on
the history of computing is already rendered as an interactive, force-directed
graph. Then:

1. Drag nodes around, scroll to zoom, hover for entity details.
2. Click a **sample question**, or type your own, and press **Ask**.
3. The graph dims to the **retrieved subgraph** and animates the **reasoning
   path**, while the answer and its sources appear on the left.

To explore your own documents, point it at text files:

```bash
cairn serve --docs path/to/your_docs/
```

### Ask questions from the terminal

```bash
cairn ask "How are Ada Lovelace and the Analytical Engine connected?" --docs data/computing
```

```
In 1843 Ada Lovelace described a method for the Analytical Engine to compute
Bernoulli numbers. (Reasoning path: Ada Lovelace -[described method]-> Analytical Engine)

reasoning path: Ada Lovelace -> Analytical Engine
sources:
  - In 1843 Ada Lovelace translated an article on the Analytical Engine ...
```

Build a graph once and reuse it: `cairn build --docs data/computing --out graph/`
then `cairn ask "..." --graph graph/`.

### Use it as a library

```python
from cairn import GraphRAG

rag = GraphRAG.from_texts([
    "Ada Lovelace worked with Charles Babbage on the Analytical Engine. "
    "She wrote the first algorithm intended for the Analytical Engine.",
    "Charles Babbage designed the Analytical Engine, a mechanical computer.",
])

answer = rag.query("How are Ada Lovelace and the Analytical Engine connected?")
print(answer.text)
print(" -> ".join(answer.path))          # Ada Lovelace -> Analytical Engine
print(answer.reasoning)                   # Ada Lovelace -[wrote first algorithm]-> Analytical Engine
```

Every answer carries its `path` through the graph, the `citations` it drew on,
and a `subgraph` payload that drives the explorer. The underlying graph is a
plain, inspectable object too: `graph.neighbors(key)`, `graph.relations_of(key)`,
and `graph.save("g.json")` / `KnowledgeGraph.load("g.json")`.

## The graph explorer

`cairn serve` renders the knowledge graph with a force-directed layout that is
hand-rolled on a canvas, in keeping with the from-scratch engine: nodes are
sized by their PageRank importance and coloured by community, and you can drag,
zoom, and pan.

![The cairn graph explorer](docs/explorer.png)

Ask a question and the view answers it visually: the graph dims to the retrieved
subgraph, the reasoning path lights up and animates between the key entities, and
the grounded answer with its sources appears alongside.

![A query highlighting the retrieved subgraph and reasoning path](docs/explorer-query.png)

> The explorer is an optional extra so the core engine stays dependency-free.
> `pip install -e ".[dev]"` (above) already includes it; a minimal install would
> add it with `pip install "cairn-rag[server]"`.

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
- [x] **Coreference**: fold lone surnames into their full-name entity (Turing into Alan Turing)
- [x] **Embeddings**: a deterministic hashing vectorizer with cosine similarity
- [x] **Graph algorithms**: PageRank, shortest-path reasoning, community detection (all from scratch)
- [x] **Hybrid retrieval**: seed entities by vector + keyword, expand over the graph, answer with a reasoning path
- [x] **Optional LLM layer**: sharper extraction and generated answers, offline fallback preserved
- [x] **Graph explorer**: an interactive, force-directed web UI that highlights the retrieved subgraph and animates the reasoning path

## Project layout

```
cairn/
  text.py         # tokenizer, sentence splitter, stable hash, stopwords
  document.py     # Document, Chunk, sentence-aware chunking
  embedding.py    # hashing vectorizer + cosine similarity
  graph.py        # KnowledgeGraph: entities, relations, adjacency, merge, save/load
  extract.py      # Extractor interface + offline rule-based extractor
  algorithms.py   # PageRank, shortest-path, community detection (from scratch)
  index.py        # vector and TF-IDF keyword indexes
  retriever.py    # hybrid graph + vector retrieval with reasoning paths
  llm.py          # optional OpenAI-compatible answerer, offline fallback
  engine.py       # GraphRAG facade: build(docs) / query(question)
  cli.py          # cairn build / ask / serve
  server/         # FastAPI app + force-directed graph explorer (static UI)
tests/            # unit tests for every module
data/computing/   # bundled public-domain corpus on the history of computing
examples/         # runnable Python examples
```

## License

MIT
