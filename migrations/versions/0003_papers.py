"""papers: arXiv metadata and abstracts for every paper a sync fetches.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
BIG_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    op.create_table(
        "papers",
        sa.Column("id", BIG_ID, autoincrement=True, nullable=False),
        sa.Column("arxiv_id", sa.String(32), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("authors", JSON, nullable=False),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("categories", JSON, nullable=False),
        sa.Column("primary_category", sa.String(32), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("license", sa.String(256), nullable=True),
        sa.Column("doi", sa.String(256), nullable=True),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("journal_ref", sa.Text(), nullable=True),
        sa.Column("source_id", sa.String(32), nullable=True),
        sa.Column("reference_list", JSON, nullable=False),
        sa.Column("cited_arxiv_ids", JSON, nullable=False),
        sa.Column(
            "fetched_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_papers_source_id_sources"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_papers")),
        sa.UniqueConstraint("arxiv_id", "version", name=op.f("uq_papers_arxiv_id")),
    )
    op.create_index(op.f("ix_papers_arxiv_id"), "papers", ["arxiv_id"])
    op.create_index(op.f("ix_papers_primary_category"), "papers", ["primary_category"])
    op.create_index(op.f("ix_papers_published_at"), "papers", ["published_at"])


def downgrade() -> None:
    op.drop_index(op.f("ix_papers_published_at"), table_name="papers")
    op.drop_index(op.f("ix_papers_primary_category"), table_name="papers")
    op.drop_index(op.f("ix_papers_arxiv_id"), table_name="papers")
    op.drop_table("papers")
