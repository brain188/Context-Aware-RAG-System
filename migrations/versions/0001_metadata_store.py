"""Metadata store: sources, ingestion_runs, index_versions, query_logs, feedback.

Revision ID: 0001
Revises:
Create Date: 2026-11-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The same column types as app/db/orm.py: JSONB and BIGINT on Postgres; JSON and
# INTEGER (so ids auto-increment) on SQLite, where the migration test runs.
JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
BIG_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def _timestamp(name: str, nullable: bool = False, now: bool = True) -> sa.Column:
    return sa.Column(
        name,
        sa.DateTime(timezone=True),
        server_default=sa.func.now() if now else None,
        nullable=nullable,
    )


def upgrade() -> None:
    op.create_table(
        "sources",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("type", sa.String(16), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("authors", JSON, nullable=False),
        sa.Column("uri", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("license", sa.String(128), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        _timestamp("ingested_at", nullable=True, now=False),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        sa.CheckConstraint("type IN ('book', 'paper')", name=op.f("ck_sources_type")),
        sa.CheckConstraint(
            "status IN ('pending', 'ingesting', 'ingested', 'failed', 'removed')",
            name=op.f("ck_sources_status"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sources")),
        sa.UniqueConstraint("content_hash", name=op.f("uq_sources_content_hash")),
    )

    op.create_table(
        "ingestion_runs",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("source_id", sa.String(32), nullable=False),
        sa.Column("job_id", sa.String(64), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("config", JSON, nullable=False),
        sa.Column("chunks_indexed", sa.Integer(), nullable=True),
        sa.Column("chunks_skipped_duplicate", sa.Integer(), nullable=True),
        sa.Column("index_version", sa.String(64), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        _timestamp("started_at"),
        _timestamp("finished_at", nullable=True, now=False),
        sa.CheckConstraint(
            "status IN ('running', 'succeeded', 'failed')", name=op.f("ck_ingestion_runs_status")
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_ingestion_runs_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_runs")),
    )
    op.create_index(op.f("ix_ingestion_runs_source_id"), "ingestion_runs", ["source_id"])

    op.create_table(
        "index_versions",
        sa.Column("id", BIG_ID, autoincrement=True, nullable=False),
        sa.Column("version", sa.String(64), nullable=False),
        sa.Column("collection", sa.String(128), nullable=False),
        sa.Column("embedder_model", sa.String(256), nullable=False),
        sa.Column("embedder_dimension", sa.Integer(), nullable=False),
        sa.Column("chunking_config_hash", sa.String(64), nullable=False),
        sa.Column("corpus_manifest_hash", sa.String(64), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("point_count", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        _timestamp("created_at"),
        _timestamp("promoted_at", nullable=True, now=False),
        sa.CheckConstraint(
            "status IN ('building', 'ready', 'active', 'retired')",
            name=op.f("ck_index_versions_status"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_index_versions")),
        sa.UniqueConstraint("version", name=op.f("uq_index_versions_version")),
    )

    op.create_table(
        "query_logs",
        sa.Column("id", BIG_ID, autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        _timestamp("created_at", now=False),
        sa.Column("session_hash", sa.String(64), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("standalone_question", sa.Text(), nullable=True),
        sa.Column("search_query", sa.Text(), nullable=True),
        sa.Column("filters", JSON, nullable=True),
        sa.Column("route", sa.String(32), nullable=True),
        sa.Column("route_reason", sa.Text(), nullable=True),
        sa.Column("cache_hit", sa.Boolean(), nullable=False),
        sa.Column("cache_similarity", sa.Float(), nullable=True),
        sa.Column("cache_match", sa.String(16), nullable=True),
        sa.Column("retrieved", JSON, nullable=False),
        sa.Column("reranked", JSON, nullable=False),
        sa.Column("top_score", sa.Float(), nullable=True),
        sa.Column("grade", sa.String(16), nullable=True),
        sa.Column("grade_reason", sa.Text(), nullable=True),
        sa.Column("grade_relevance", JSON, nullable=False),
        sa.Column("search_retries", JSON, nullable=False),
        sa.Column("retried_without_filters", sa.Boolean(), nullable=False),
        sa.Column("context_chunks", JSON, nullable=False),
        sa.Column("context_tokens", sa.Integer(), nullable=True),
        sa.Column("grounding", sa.String(16), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("answer", sa.Text(), nullable=True),
        sa.Column("citations", JSON, nullable=False),
        sa.Column("latency_ms", JSON, nullable=False),
        sa.Column("total_latency_ms", sa.Float(), nullable=True),
        sa.Column("index_version", sa.String(64), nullable=True),
        sa.Column("prompt_version", sa.String(16), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("llm_calls", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("llm_usage", JSON, nullable=False),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('answered', 'low_confidence', 'not_covered', 'error', 'cancelled', "
            "'incomplete')",
            name=op.f("ck_query_logs_status"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_query_logs")),
        sa.UniqueConstraint("request_id", name=op.f("uq_query_logs_request_id")),
    )
    op.create_index(op.f("ix_query_logs_created_at"), "query_logs", ["created_at"])
    op.create_index(op.f("ix_query_logs_session_hash"), "query_logs", ["session_hash"])
    op.create_index(op.f("ix_query_logs_status"), "query_logs", ["status"])

    op.create_table(
        "feedback",
        sa.Column("id", BIG_ID, autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(64), nullable=False),
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("chunk_id", sa.String(64), nullable=True),
        _timestamp("created_at"),
        sa.CheckConstraint("rating IN (-1, 1)", name=op.f("ck_feedback_rating")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_feedback")),
    )
    op.create_index(op.f("ix_feedback_request_id"), "feedback", ["request_id"])


def downgrade() -> None:
    op.drop_table("feedback")
    op.drop_table("query_logs")
    op.drop_table("index_versions")
    op.drop_table("ingestion_runs")
    op.drop_table("sources")
