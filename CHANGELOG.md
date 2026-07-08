# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Knowledge graph core**: a from-scratch, mergeable `KnowledgeGraph` with
  typed, weighted, evidence-carrying relations, an undirected adjacency index,
  and JSON persistence. No networkx.
- **Offline extraction**: a deterministic rule-based entity and relation
  extractor, plus sentence-aware overlapping chunking and a hashing vectorizer,
  so a graph can be built with no model or API key.
- **Graph algorithms from scratch**: PageRank (weighted power iteration),
  shortest-path reasoning, and greedy-modularity community detection.
- **Hybrid retrieval**: seed entities by vector and keyword similarity, expand
  over the graph, and return a reasoning path between the key entities along
  with the evidence chunks.
- **GraphRAG engine**: a `build` / `query` facade whose answers carry the
  reasoning path, citations, and a subgraph payload. Extractive and offline by
  default, with an optional OpenAI-compatible answerer.
- **Coreference resolution**: lone surnames and given names are folded into the
  full-name entity they abbreviate, and sentence-opener words are trimmed from
  entity spans, so reasoning paths read cleanly.
- **Command line**: `cairn build`, `cairn ask`, and `cairn serve`.
- **Graph explorer**: an optional web UI (behind the `server` extra) that
  renders the graph with a hand-rolled force-directed layout and, on a question,
  highlights the retrieved subgraph and animates the reasoning path.
- A bundled public-domain corpus on the history of computing, runnable examples,
  and an architecture guide.

## [0.1.0]

- Initial release.
