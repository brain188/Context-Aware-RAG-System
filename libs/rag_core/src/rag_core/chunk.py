"""What a chunk is: written by the pipeline into the vector index, read by retrieval.

Changing ChunkMetadata, or what the chunker puts in it, changes every chunk:
bump CHUNK_SCHEMA_VERSION and build a new index version
(`python -m pipeline.index_registry build`).

Version history:
- 1: book, chapter, section, pages, source_path, content_hash; section_id and
  chunk_index for neighbour lookups.
- 2: every chunk names its source (source_type, source_id), its neighbours
  (prev/next_chunk_id) and the build it was written to (index_version). Papers
  also carry their arXiv metadata. Fields added in v2 have defaults, so a v1
  payload still loads (an old build can still serve after a rollback).
"""

from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

# Version of what a chunk is: ChunkMetadata's fields and the chunker's output. Bump it on
# any change to either; the pipeline then refuses to add chunks to an index built with
# another version, so old and new chunks never mix (build a new index version instead).
CHUNK_SCHEMA_VERSION = 2

SourceType = Literal["book", "paper"]


class ChunkMetadata(BaseModel):
    """Metadata attached to every chunk — written by the pipeline, read by retrieval."""

    # The document's title: the book's, or the paper's. Filters and citations use it.
    book: str
    chapter: str  # a book's chapter; a paper's top-level section ("3 Model Architecture")
    section: str  # the heading the text sits under ("3.2 Attention")
    page_start: int
    page_end: int
    source_path: str
    content_hash: str  # SHA-256 of chunk text; used for deduplication
    # Neighbour links for small-to-big context (app/services/context_expander.py).
    section_id: str | None = None  # same for every chunk cut from one section (or merged run)
    chunk_index: int | None = None  # position in the document, in reading order

    # --- v2 ---------------------------------------------------------------------------
    # Absent from v1 payloads, which therefore read as 1; the chunker writes the current one.
    schema_version: int = 1
    source_type: SourceType = "book"
    # Stable id of the document version: "book:<sha256 prefix>" or "arxiv:<id>v<version>".
    source_id: str | None = None
    # The chunks before and after this one in reading order (None at either end).
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    index_version: str | None = None  # the build written to, e.g. "chunks_v3"

    # Papers only.
    arxiv_id: str | None = None  # without version, e.g. "1706.03762"
    authors: list[str] = Field(default_factory=list)
    published_at: datetime | None = None  # first version's submission time (UTC)
    categories: list[str] = Field(default_factory=list)  # primary category first
    license: str | None = None  # license URL as arXiv records it


class Chunk(BaseModel):
    """A single text chunk with its metadata and an optional embedding vector."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None
