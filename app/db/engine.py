"""Async SQLAlchemy engine and session factory for the metadata store.

The store is optional: with DATABASE_URL unset the app runs without it and
create_database() returns None. Nothing connects here; the pool opens a
connection on first use, so a database that is down never blocks startup.
"""

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings

SessionFactory = async_sessionmaker[AsyncSession]


class Database:
    """An engine and its session factory, owned by the app for its whole lifetime."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        # Repositories return rows after commit; expiring them would force a reload
        # (lazy I/O, which async sessions forbid) on first attribute access.
        self.sessions: SessionFactory = async_sessionmaker(engine, expire_on_commit=False)

    @property
    def display_url(self) -> str:
        """The URL with the password masked, safe to log."""
        return self.engine.url.render_as_string(hide_password=True)

    async def ping(self) -> None:
        """Run SELECT 1; raises whatever the driver raises when the database is unreachable."""
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def aclose(self) -> None:
        """Close every pooled connection."""
        await self.engine.dispose()


def build_engine(url: str, settings: Settings) -> AsyncEngine:
    """An async engine for *url*, with pool sizes and timeouts from *settings*."""
    if make_url(url).get_backend_name() == "sqlite":
        # Tests and quick local runs: SQLite has no server, so no pool or timeouts.
        return create_async_engine(url)
    connect_args: dict[str, float] = {}
    if make_url(url).get_driver_name() == "asyncpg":
        connect_args = {
            "timeout": settings.database_timeout_seconds,  # connecting
            "command_timeout": settings.database_timeout_seconds,  # each statement
        }
    return create_async_engine(
        url,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_timeout=settings.database_timeout_seconds,
        # Drop connections the server closed while idle (restart, idle timeout).
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def create_database(settings: Settings) -> Database | None:
    """The metadata store from DATABASE_URL, or None when it is not configured."""
    if not settings.database_url:
        return None
    return Database(build_engine(settings.database_url, settings))
