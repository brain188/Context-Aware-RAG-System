"""Index registry: build config and books on index_versions; the answering build on query_logs.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

_STATUS_OLD = "status IN ('building', 'ready', 'active', 'retired')"
_STATUS_NEW = "status IN ('building', 'ready', 'active', 'retired', 'failed')"


def upgrade() -> None:
    # batch_alter_table: plain ALTERs on Postgres; a table copy on SQLite (tests).
    with op.batch_alter_table("index_versions") as batch:
        # Server defaults fill rows that exist already.
        batch.add_column(sa.Column("config", JSON, nullable=False, server_default="{}"))
        batch.add_column(sa.Column("books", JSON, nullable=False, server_default="[]"))
        batch.drop_constraint(op.f("ck_index_versions_status"), type_="check")
        batch.create_check_constraint(op.f("ck_index_versions_status"), _STATUS_NEW)

    with op.batch_alter_table("query_logs") as batch:
        batch.add_column(sa.Column("index_collection", sa.String(128), nullable=True))
        batch.create_index(op.f("ix_query_logs_index_collection"), ["index_collection"])


def downgrade() -> None:
    with op.batch_alter_table("query_logs") as batch:
        batch.drop_index(op.f("ix_query_logs_index_collection"))
        batch.drop_column("index_collection")

    op.execute("UPDATE index_versions SET status = 'retired' WHERE status = 'failed'")
    with op.batch_alter_table("index_versions") as batch:
        batch.drop_constraint(op.f("ck_index_versions_status"), type_="check")
        batch.create_check_constraint(op.f("ck_index_versions_status"), _STATUS_OLD)
        batch.drop_column("books")
        batch.drop_column("config")
