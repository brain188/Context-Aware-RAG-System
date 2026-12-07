"""Tables of the metadata store: sources, papers, ingestion runs, index versions, queries,
feedback.

Qdrant holds the chunks and vectors; these tables hold everything about them that
is relational or append-only: what was ingested and when, which index build is
live, and one row per query with what it retrieved and what it cost.

Conventions:
- Enumerated values are strings guarded by CHECK constraints (no Postgres ENUM
  types), so adding a value is a one-line migration.
- JSON columns are JSONB on Postgres and plain JSON elsewhere (SQLite in tests).
- Timestamps are timezone-aware, UTC.
- The schema changes only through Alembic (`migrations/`); a test fails when this
  file and the migrations drift apart.
"""

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Literal, get_args

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# JSONB on Postgres (indexable, compact); JSON on SQLite for the tests.
JsonType = JSON().with_variant(JSONB(), "postgresql")
# SQLite only auto-increments an INTEGER primary key, not BIGINT.
BigId = BigInteger().with_variant(Integer(), "sqlite")

SourceType = Literal["book", "paper"]
SourceStatus = Literal["pending", "ingesting", "ingested", "failed", "removed"]
RunStatus = Literal["running", "succeeded", "failed"]
# failed: a build that stopped part-way; it is never promoted.
IndexStatus = Literal["building", "ready", "active", "retired", "failed"]
# The query statuses RagPipeline writes (QueryLogRecord.status).
QueryStatus = Literal[
    "answered", "low_confidence", "not_covered", "error", "cancelled", "incomplete"
]


def _in(column: str, values: object) -> str:
    """CHECK expression limiting *column* to the members of a Literal type."""
    members = ", ".join(f"'{v}'" for v in get_args(values))
    return f"{column} IN ({members})"


def _new_id() -> str:
    return uuid.uuid4().hex


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _created_at() -> Mapped[datetime]:
    # Set in Python so a row returned after commit has it without a reload (async
    # sessions cannot lazy-load); the server default covers rows inserted by hand.
    return mapped_column(DateTime(timezone=True), default=_utcnow, server_default=func.now())


class Base(DeclarativeBase):
    """Declarative base with fixed constraint names, so migrations can refer to them."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {dict[str, Any]: JsonType, list[Any]: JsonType}


class Source(Base):
    """One document in the library: a book, or an arXiv paper whose full text is indexed."""

    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint(_in("type", SourceType), name="type"),
        CheckConstraint(_in("status", SourceStatus), name="status"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    type: Mapped[str] = mapped_column(String(16))
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[list[Any]] = mapped_column(default=list)
    # Local path for a book, URL for a paper.
    uri: Mapped[str] = mapped_column(Text)
    # sha256 of the file's bytes: the same document under another name is one source.
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    license: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default="pending")
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )


class Paper(Base):
    """One version of an arXiv paper the sync has seen: the cheap tier, metadata and abstract.

    Every paper a sync fetches lands here (the candidate pool for recommendations);
    only those added to the library have a source_id, a license and their references.
    """

    __tablename__ = "papers"
    __table_args__ = (UniqueConstraint("arxiv_id", "version"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    arxiv_id: Mapped[str] = mapped_column(String(32), index=True)  # without version
    version: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[list[Any]] = mapped_column(default=list)
    abstract: Mapped[str] = mapped_column(Text, default="")
    categories: Mapped[list[Any]] = mapped_column(default=list)  # primary first
    primary_category: Mapped[str | None] = mapped_column(String(32), index=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    license: Mapped[str | None] = mapped_column(String(256))
    doi: Mapped[str | None] = mapped_column(String(256))
    comment: Mapped[str | None] = mapped_column(Text)
    journal_ref: Mapped[str | None] = mapped_column(Text)
    # Set once the full text is in the library.
    source_id: Mapped[str | None] = mapped_column(ForeignKey("sources.id", ondelete="SET NULL"))
    # The paper's reference list as parsed from its PDF, and the arXiv ids it cites
    # (co-citation signals for recommendations). Empty until it is in the library.
    reference_list: Mapped[list[Any]] = mapped_column(default=list)
    cited_arxiv_ids: Mapped[list[Any]] = mapped_column(default=list)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )


class IngestionRun(Base):
    """One attempt to ingest one source; a source keeps every run it ever had."""

    __tablename__ = "ingestion_runs"
    __table_args__ = (CheckConstraint(_in("status", RunStatus), name="status"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="running")
    # Settings that shaped the chunks (chunk sizes, embedder), to explain a later diff.
    config: Mapped[dict[str, Any]] = mapped_column(default=dict)
    chunks_indexed: Mapped[int | None] = mapped_column(Integer)
    chunks_skipped_duplicate: Mapped[int | None] = mapped_column(Integer)
    index_version: Mapped[str | None] = mapped_column(String(64))
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexVersion(Base):
    """One build of the vector index (a Qdrant collection); filled by TASKLIST 1.4."""

    __tablename__ = "index_versions"
    __table_args__ = (CheckConstraint(_in("status", IndexStatus), name="status"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(64), unique=True)  # e.g. chunks_v3
    collection: Mapped[str] = mapped_column(String(128))
    embedder_model: Mapped[str] = mapped_column(String(256))
    embedder_dimension: Mapped[int] = mapped_column(Integer)
    chunking_config_hash: Mapped[str] = mapped_column(String(64))
    corpus_manifest_hash: Mapped[str] = mapped_column(String(64))
    schema_version: Mapped[int] = mapped_column(Integer)
    point_count: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="building")
    # The settings the build was made with (embedder, chunking, BM25), to see what two
    # builds differ in, and the books in it: [{"title", "source_path", "sha256", "chunks"}].
    config: Mapped[dict[str, Any]] = mapped_column(default=dict)
    books: Mapped[list[Any]] = mapped_column(default=list)
    created_at: Mapped[datetime] = _created_at()
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class QueryLog(Base):
    """One row per query, from services.query_logger.QueryLogRecord.

    Holds what is needed to reproduce and judge the query (chunk ids and scores,
    grade, versions, timings, tokens, the answer) but never chunk text. The session
    id is hashed before it gets here.
    """

    __tablename__ = "query_logs"
    __table_args__ = (CheckConstraint(_in("status", QueryStatus), name="status"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    session_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    question: Mapped[str] = mapped_column(Text)
    # The follow-up rewritten as a standalone question, and the search query the
    # answer's chunks came from when a grader-triggered rewrite was adopted.
    standalone_question: Mapped[str | None] = mapped_column(Text)
    search_query: Mapped[str | None] = mapped_column(Text)
    filters: Mapped[dict[str, Any] | None] = mapped_column()
    route: Mapped[str | None] = mapped_column(String(32))
    route_reason: Mapped[str | None] = mapped_column(Text)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_similarity: Mapped[float | None] = mapped_column(Float)
    cache_match: Mapped[str | None] = mapped_column(String(16))
    # [{"chunk_id": ..., "score": ...}] after fusion and after reranking.
    retrieved: Mapped[list[Any]] = mapped_column(default=list)
    reranked: Mapped[list[Any]] = mapped_column(default=list)
    # Best rerank score: the cheapest signal of how well the library covered the question.
    top_score: Mapped[float | None] = mapped_column(Float)
    grade: Mapped[str | None] = mapped_column(String(16))
    grade_reason: Mapped[str | None] = mapped_column(Text)
    grade_relevance: Mapped[dict[str, Any]] = mapped_column(default=dict)
    search_retries: Mapped[list[Any]] = mapped_column(default=list)
    retried_without_filters: Mapped[bool] = mapped_column(Boolean, default=False)
    context_chunks: Mapped[list[Any]] = mapped_column(default=list)
    context_tokens: Mapped[int | None] = mapped_column(Integer)
    grounding: Mapped[str | None] = mapped_column(String(16))
    # The per-sentence grounding check: flagged sentences, unsupported ratio, checker.
    verification: Mapped[dict[str, Any] | None] = mapped_column()
    unsupported_ratio: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), index=True)
    answer: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[list[Any]] = mapped_column(default=list)  # cited chunk ids
    latency_ms: Mapped[dict[str, Any]] = mapped_column(default=dict)  # per stage + total
    total_latency_ms: Mapped[float | None] = mapped_column(Float)
    index_version: Mapped[str | None] = mapped_column(String(64))
    # The build that answered (joins index_versions.version).
    index_collection: Mapped[str | None] = mapped_column(String(128), index=True)
    prompt_version: Mapped[str] = mapped_column(String(16))
    model: Mapped[str] = mapped_column(String(128))  # the generation model
    # Sums over every LLM call of the query; llm_usage splits them per model.
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    llm_usage: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Filled once prices are configured (TASKLIST 4.8); NULL until then.
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
    error: Mapped[str | None] = mapped_column(Text)


class Feedback(Base):
    """A reader's verdict on one answer.

    Joined to query_logs on request_id with no foreign key: the query row is
    written in the background and may land after feedback on a fast click.
    """

    __tablename__ = "feedback"
    __table_args__ = (CheckConstraint("rating IN (-1, 1)", name="rating"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    rating: Mapped[int] = mapped_column(SmallInteger)  # 1 = thumbs up, -1 = thumbs down
    comment: Mapped[str | None] = mapped_column(Text)
    # The citation the reader opened, if any.
    chunk_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = _created_at()
