"""Documents and chunking.

A :class:`Document` is raw source text with an id and optional title. Before
anything else happens, documents are split into overlapping :class:`Chunk`
pieces on sentence boundaries, so extraction and retrieval work on passages
small enough to be specific but large enough to carry context.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cairn.text import sentences


@dataclass(frozen=True)
class Document:
    """A source document: an id, its text, and optional title/metadata."""

    id: str
    text: str
    title: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A contiguous passage of a document."""

    id: str
    doc_id: str
    text: str
    index: int  # position of this chunk within its document (0-based)


def chunk_document(
    document: Document,
    max_chars: int = 800,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split a document into overlapping, sentence-aligned chunks.

    Sentences are packed into a chunk until adding the next would exceed
    ``max_chars``; the last ``overlap_sentences`` then carry over to the start
    of the following chunk so context is not severed at a boundary. A document
    with no sentence breaks yields a single chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")

    sents = sentences(document.text)
    if not sents:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    length = 0

    def flush() -> None:
        if not current:
            return
        text = " ".join(current)
        chunks.append(
            Chunk(
                id=f"{document.id}#{len(chunks)}", doc_id=document.id, text=text, index=len(chunks)
            )
        )

    for sentence in sents:
        addition = len(sentence) + (1 if current else 0)
        if current and length + addition > max_chars:
            flush()
            carry = current[-overlap_sentences:] if overlap_sentences else []
            current = list(carry)
            length = sum(len(s) + 1 for s in current)
        current.append(sentence)
        length += addition

    flush()
    return chunks


def chunk_documents(documents: list[Document], **kwargs: int) -> list[Chunk]:
    """Chunk many documents, preserving order."""
    out: list[Chunk] = []
    for document in documents:
        out.extend(chunk_document(document, **kwargs))
    return out
