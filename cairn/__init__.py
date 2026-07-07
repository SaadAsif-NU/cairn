"""cairn: a GraphRAG knowledge engine built from scratch.

Turn a corpus of documents into a queryable knowledge graph: chunk the text,
extract entities and relations, and (from Day 2) retrieve over the graph to
answer questions with a reasoning path. The core depends only on NumPy.
"""

from __future__ import annotations

from cairn.algorithms import communities, pagerank, path_relations, shortest_path
from cairn.document import Chunk, Document, chunk_document, chunk_documents
from cairn.embedding import HashingVectorizer, cosine
from cairn.engine import Answer, GraphRAG
from cairn.extract import Extractor, RuleBasedExtractor, build_graph
from cairn.graph import Entity, KnowledgeGraph, Relation
from cairn.index import KeywordIndex, VectorIndex
from cairn.retriever import Retrieval, Retriever

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "Entity",
    "Extractor",
    "GraphRAG",
    "HashingVectorizer",
    "KeywordIndex",
    "KnowledgeGraph",
    "Relation",
    "Retrieval",
    "Retriever",
    "RuleBasedExtractor",
    "VectorIndex",
    "__version__",
    "build_graph",
    "chunk_document",
    "chunk_documents",
    "communities",
    "cosine",
    "pagerank",
    "path_relations",
    "shortest_path",
]
