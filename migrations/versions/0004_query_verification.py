"""query_logs: the per-sentence grounding check of each answer.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    with op.batch_alter_table("query_logs") as batch:
        batch.add_column(sa.Column("verification", JSON, nullable=True))
        batch.add_column(sa.Column("unsupported_ratio", sa.Float(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("query_logs") as batch:
        batch.drop_column("unsupported_ratio")
        batch.drop_column("verification")
