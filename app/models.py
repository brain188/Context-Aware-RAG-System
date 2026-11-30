"""Pydantic schemas for all HTTP request/response types and internal DTOs.

ChunkMetadata is the shared contract between the offline ingestion pipeline and
online retrieval. Freeze it before building either side — any change requires
re-ingesting the vector store.
"""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Pipeline / ingestion contract (shared with pipeline/)
# ---------------------------------------------------------------------------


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


class ScoredChunk(BaseModel):
    """A retrieved chunk with the score assigned by the stage that produced it.

    Hybrid retrieval scores are RRF scores; reranker scores are cross-encoder
    relevance. Higher is better in both cases, but the scales are not comparable.
    """

    chunk: Chunk
    score: float


# ---------------------------------------------------------------------------
# Retrieval scoping
# ---------------------------------------------------------------------------


def _check_page_range(page_from: int | None, page_to: int | None) -> None:
    """Raise ValueError when both bounds are set and inverted."""
    if page_from is not None and page_to is not None and page_from > page_to:
        raise ValueError(f"page_from ({page_from}) must be <= page_to ({page_to})")


class RetrievalFilter(BaseModel):
    """Metadata constraints that scope retrieval; all fields that are set must match (AND)."""

    books: list[str] | None = Field(None, min_length=1)  # match any of these book titles
    chapter: str | None = Field(None, min_length=1)  # exact chapter heading as ingested
    page_from: int | None = Field(None, ge=1)  # keep chunks overlapping [page_from, page_to]
    page_to: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _page_range_ordered(self) -> RetrievalFilter:
        _check_page_range(self.page_from, self.page_to)
        return self


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """A verified source reference attached to an answer."""

    book: str
    chapter: str
    section: str
    page_start: int
    page_end: int
    chunk_id: str
    score: float  # rerank score; higher = more relevant
    label: str = ""  # human-readable "Book → Chapter → pp. x–y"
    marker: str = ""  # inline marker used in the answer text, e.g. "[S1]"


# ---------------------------------------------------------------------------
# Query API
# ---------------------------------------------------------------------------

# How the answer was produced; clients should flag anything but "answered".
AnswerStatus = Literal["answered", "low_confidence", "not_covered"]


class QueryRequest(BaseModel):
    """Incoming user query with optional retrieval constraints."""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    book_filter: list[str] | None = None  # restrict search to these books
    chapter_filter: str | None = None
    page_from: int | None = Field(None, ge=1)
    page_to: int | None = Field(None, ge=1)
    top_k: int | None = Field(None, ge=1, le=50)

    @model_validator(mode="after")
    def _page_range_ordered(self) -> QueryRequest:
        _check_page_range(self.page_from, self.page_to)
        return self


class StreamToken(BaseModel):
    """A single token emitted during SSE streaming."""

    token: str
    request_id: str


class Answer(BaseModel):
    """Final answer payload, sent after the last stream token.

    Authoritative over the streamed tokens: guardrails may rewrite the text
    after streaming (e.g. strip an invalid citation marker).
    """

    text: str
    citations: list[Citation]
    request_id: str
    session_id: str | None = None
    status: AnswerStatus = "answered"
    cache_hit: bool = False


class QueryResponse(BaseModel):
    """Non-streaming query response (used in tests and sync clients)."""

    answer: Answer
    request_id: str


# ---------------------------------------------------------------------------
# Ingest API
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    """Request to ingest a single PDF book."""

    source_path: str = Field(..., description="Absolute or relative path to the PDF")
    book_title: str = Field(..., description="Human-readable title used as the metadata key")
    force_reingest: bool = False


class IngestResponse(BaseModel):
    """Result summary of an ingestion run."""

    book_title: str
    chunks_indexed: int
    chunks_skipped_duplicate: int
    elapsed_seconds: float
    status: str  # "ok" | "error"
    detail: str | None = None


IngestJobState = Literal["queued", "running", "succeeded", "failed"]


class IngestJob(BaseModel):
    """Status of an asynchronous ingest started via POST /api/ingest."""

    job_id: str
    book_title: str
    source_path: str
    state: IngestJobState
    result: IngestResponse | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Library browsing
# ---------------------------------------------------------------------------


class BookInfo(BaseModel):
    """One indexed book and its chapters, for populating UI filters."""

    title: str
    chunk_count: int
    chapters: list[str]


class LibraryResponse(BaseModel):
    """Everything currently indexed."""

    books: list[BookInfo]


class ChunkSource(BaseModel):
    """A stored chunk's text and location, for checking a citation against its source."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class DependencyStatus(BaseModel):
    """Health status of a single external dependency."""

    healthy: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    """Aggregated health of all dependencies."""

    status: str  # "healthy" | "degraded" | "unhealthy"
    qdrant: DependencyStatus
    redis: DependencyStatus
    embedding_model: DependencyStatus
    # Metadata store (query log rows); None when DATABASE_URL is not configured.
    database: DependencyStatus | None = None


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """Standard error envelope returned for all HTTP error responses."""

    error: str
    detail: str | None = None
    request_id: str | None = None
