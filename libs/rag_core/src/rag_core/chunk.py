"""What a chunk is: written by the pipeline into the vector index, read by retrieval.

Changing ChunkMetadata, or what the chunker puts in it, changes every chunk:
bump CHUNK_SCHEMA_VERSION and build a new index version
(`python -m pipeline.index_registry build`).
"""

from uuid import uuid4

from pydantic import BaseModel, Field

# Version of what a chunk is: ChunkMetadata's fields and the chunker's output. Bump it on
# any change to either; the pipeline then refuses to add chunks to an index built with
# another version, so old and new chunks never mix (build a new index version instead).
CHUNK_SCHEMA_VERSION = 1


class ChunkMetadata(BaseModel):
    """Metadata attached to every chunk — written by the pipeline, read by retrieval."""

    book: str
    chapter: str
    section: str
    page_start: int
    page_end: int
    source_path: str
    content_hash: str  # SHA-256 of chunk text; used for deduplication
    # Neighbour links for small-to-big context (app/services/context_expander.py).
    # Optional so chunks ingested before they existed still load; those are not expanded.
    section_id: str | None = None  # same for every chunk cut from one section (or merged run)
    chunk_index: int | None = None  # position in the book, in reading order


class Chunk(BaseModel):
    """A single text chunk with its metadata and an optional embedding vector."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    metadata: ChunkMetadata
    embedding: list[float] | None = None
