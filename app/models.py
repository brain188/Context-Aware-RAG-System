"""Pydantic schemas for all HTTP request/response types and internal DTOs.

Chunk and ChunkMetadata, the contract between the ingestion pipeline and
retrieval, live in libs/rag_core (rag_core.chunk) and are re-exported here; so is
the ingest job status the API returns (rag_core.jobs).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

# Re-exported, so app code imports every schema from app.models.
from rag_core.chunk import CHUNK_SCHEMA_VERSION, Chunk, ChunkMetadata, SourceType  # noqa: F401
from rag_core.jobs import IngestJobStatus  # noqa: F401

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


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


def _check_paper_filters(source_type: str | None, latest_papers: int | None) -> None:
    """Raise ValueError for "latest N papers" restricted to books."""
    if latest_papers is not None and source_type == "book":
        raise ValueError("latest_papers selects papers; it cannot go with source_type='book'")


class RetrievalFilter(BaseModel):
    """Metadata constraints that scope retrieval; all fields that are set must match (AND)."""

    books: list[str] | None = Field(None, min_length=1)  # match any of these book titles
    chapter: str | None = Field(None, min_length=1)  # exact chapter heading as ingested
    page_from: int | None = Field(None, ge=1)  # keep chunks overlapping [page_from, page_to]
    page_to: int | None = Field(None, ge=1)
    source_type: SourceType | None = None  # books only, or papers only
    published_after: date | None = None  # papers first submitted on or after this day
    latest_papers: int | None = Field(None, ge=1, le=50)  # the N most recent papers only
    # The papers latest_papers resolved to; set by retrieval, not by clients.
    arxiv_ids: list[str] | None = None

    @model_validator(mode="after")
    def _ranges_valid(self) -> RetrievalFilter:
        _check_page_range(self.page_from, self.page_to)
        _check_paper_filters(self.source_type, self.latest_papers)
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
    # Human-readable: "Book → Chapter → pp. x–y", or "arXiv:1706.03762 §3.2 p.5" for a paper.
    label: str = ""
    marker: str = ""  # inline marker used in the answer text, e.g. "[S1]"
    source_type: SourceType = "book"
    arxiv_id: str | None = None  # papers: link as https://arxiv.org/abs/<arxiv_id>
    # The document's id, for its page images (GET /api/pages); None for chunks indexed
    # before contract v2.
    source_id: str | None = None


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
    source_type: SourceType | None = None  # "book" or "paper"
    published_after: date | None = None  # papers submitted on or after (YYYY-MM-DD)
    latest_papers: int | None = Field(None, ge=1, le=50)  # search the N newest papers only
    top_k: int | None = Field(None, ge=1, le=50)
    # Run every LLM call of this query on the local Ollama model (OLLAMA_GENERATION_MODEL).
    private: bool = False

    @model_validator(mode="after")
    def _ranges_valid(self) -> QueryRequest:
        _check_page_range(self.page_from, self.page_to)
        _check_paper_filters(self.source_type, self.latest_papers)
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


# How well one answer sentence is backed by the source(s) it cites.
SupportVerdict = Literal["supported", "partial", "unsupported"]


class SentenceCheck(BaseModel):
    """One cited sentence of an answer, checked against its sources."""

    sentence: str  # the sentence without its markers
    markers: list[str]  # the markers it cites, e.g. ["[S1]", "[S3]"]
    verdict: SupportVerdict
    reason: str | None = None


class Verification(BaseModel):
    """The grounding check of an answer, sent after it (SSE event `verification`).

    `status` is the answer's final status: an answer whose share of unsupported
    sentences is over GROUNDING_MAX_UNSUPPORTED_RATIO becomes low_confidence.
    """

    request_id: str
    state: Literal["verified", "skipped", "failed"]
    checker: str | None = None  # "llm:<model>" or "nli:<model>"
    checked: int = 0  # cited sentences checked
    uncited: int = 0  # sentences with no marker (not checked)
    flagged: list[SentenceCheck] = Field(default_factory=list)  # partial and unsupported
    unsupported_ratio: float = 0.0  # unsupported / checked
    status: AnswerStatus = "answered"
    detail: str | None = None  # why it was skipped or failed


class QueryResponse(BaseModel):
    """Non-streaming query response (used in tests and sync clients)."""

    answer: Answer
    request_id: str
    verification: Verification | None = None


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

FeedbackRating = Literal["up", "down"]
# Stored as 1 / -1 (feedback.rating).
RATING_VALUES: dict[str, int] = {"up": 1, "down": -1}


class FeedbackRequest(BaseModel):
    """A reader's verdict on one answer, sent after it arrived."""

    # The answered query's id: Answer.request_id (also the X-Request-ID response header).
    request_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    rating: FeedbackRating
    comment: str | None = Field(None, max_length=2000)
    # The citation the reader opened, if any: one of the answer's Citation.chunk_id values.
    chunk_id: UUID | None = None


class FeedbackReceipt(BaseModel):
    """The stored verdict."""

    feedback_id: int
    request_id: str
    rating: FeedbackRating
    comment: str | None = None
    chunk_id: str | None = None
    created_at: datetime


# ---------------------------------------------------------------------------
# Library browsing
# ---------------------------------------------------------------------------


class BookInfo(BaseModel):
    """One indexed document (book or paper) and its chapters, for populating UI filters."""

    title: str
    chunk_count: int
    chapters: list[str]  # a paper's top-level sections
    source_type: SourceType = "book"


class LibraryResponse(BaseModel):
    """Everything currently indexed."""

    books: list[BookInfo]


class ChunkSource(BaseModel):
    """A stored chunk's text and location, for checking a citation against its source."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata


class ApiInfo(BaseModel):
    """What this API offers, for clients to adapt to (GET /api/info)."""

    model: str  # "<provider>:<model>" answering by default
    private_model: str | None = None  # "ollama:<model>" when private mode is on
    page_images: bool = True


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
