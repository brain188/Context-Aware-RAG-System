"""Alembic environment: runs migrations over the app's async driver (asyncpg).

The URL comes from, in order: `alembic -x url=...`, the sqlalchemy.url option
(set by tests), DATABASE_URL in the environment, then app settings (infra/.env).
"""

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import normalize_database_url
from app.db.orm import Base

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    # Keep the app's loggers alive when migrations run inside another process (tests).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _database_url() -> str:
    url = (
        context.get_x_argument(as_dictionary=True).get("url")
        or config.get_main_option("sqlalchemy.url")
        or os.environ.get("DATABASE_URL")
    )
    if not url:
        # Imported here: Settings validates LLM keys, which a migration does not need
        # when DATABASE_URL is given directly.
        from app.config import get_settings

        url = get_settings().database_url
    if not url:
        raise RuntimeError(
            "No database URL: set DATABASE_URL (infra/.env or the environment), "
            "or pass `alembic -x url=postgresql+asyncpg://...`."
        )
    return normalize_database_url(url)


def _configure(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        # SQLite cannot ALTER most things; batch mode rebuilds the table instead.
        render_as_batch=connection.dialect.name == "sqlite",
    )
    with context.begin_transaction():
        context.run_migrations()


async def _run_online() -> None:
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_configure)
    finally:
        await engine.dispose()


def _run_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    _run_offline()
else:
    asyncio.run(_run_online())
