"""sources and ingestion_runs: what is in the library and every attempt to ingest it."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.db.engine import SessionFactory
from app.db.orm import IngestionRun, RunStatus, Source, SourceStatus, SourceType


class SourceRepository:
    """Register library documents and track their ingest status."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def upsert(
        self,
        *,
        type: SourceType,
        title: str,
        uri: str,
        content_hash: str,
        authors: list[str] | None = None,
        license: str | None = None,
    ) -> Source:
        """Create the source, or update the one with the same content hash.

        The hash identifies the document, so a renamed or moved file updates its
        title and location instead of becoming a second source.
        """
        async with self._sessions.begin() as session:
            source = await session.scalar(select(Source).where(Source.content_hash == content_hash))
            if source is None:
                source = Source(type=type, content_hash=content_hash, status="pending")
                session.add(source)
            source.title = title
            source.uri = uri
            source.authors = authors or []
            source.license = license
        return source

    async def get(self, source_id: str) -> Source | None:
        async with self._sessions() as session:
            return await session.get(Source, source_id)

    async def get_by_hash(self, content_hash: str) -> Source | None:
        async with self._sessions() as session:
            return await session.scalar(select(Source).where(Source.content_hash == content_hash))

    async def list_all(self, status: SourceStatus | None = None) -> list[Source]:
        """All sources (optionally only those with *status*), by title."""
        stmt = select(Source).order_by(Source.title)
        if status is not None:
            stmt = stmt.where(Source.status == status)
        async with self._sessions() as session:
            return list(await session.scalars(stmt))

    async def set_status(self, source_id: str, status: SourceStatus) -> None:
        """Set the status; "ingested" also stamps ingested_at.

        Raises:
            KeyError: if no source has this id.
        """
        async with self._sessions.begin() as session:
            source = await session.get(Source, source_id)
            if source is None:
                raise KeyError(source_id)
            source.status = status
            if status == "ingested":
                source.ingested_at = datetime.now(timezone.utc)


class IngestionRunRepository:
    """Open and close ingestion_runs rows."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def start(
        self, source_id: str, *, job_id: str | None = None, config: dict[str, Any] | None = None
    ) -> IngestionRun:
        """Record that an ingest of *source_id* started."""
        run = IngestionRun(source_id=source_id, job_id=job_id, config=config or {})
        async with self._sessions.begin() as session:
            session.add(run)
        return run

    async def finish(
        self,
        run_id: str,
        *,
        status: RunStatus,
        chunks_indexed: int | None = None,
        chunks_skipped_duplicate: int | None = None,
        index_version: str | None = None,
        error: str | None = None,
    ) -> None:
        """Record how the run ended.

        Raises:
            KeyError: if no run has this id.
        """
        async with self._sessions.begin() as session:
            run = await session.get(IngestionRun, run_id)
            if run is None:
                raise KeyError(run_id)
            run.status = status
            run.chunks_indexed = chunks_indexed
            run.chunks_skipped_duplicate = chunks_skipped_duplicate
            run.index_version = index_version
            run.error = error
            run.finished_at = datetime.now(timezone.utc)

    async def for_source(self, source_id: str) -> list[IngestionRun]:
        """Every run of *source_id*, newest first."""
        stmt = (
            select(IngestionRun)
            .where(IngestionRun.source_id == source_id)
            .order_by(IngestionRun.started_at.desc())
        )
        async with self._sessions() as session:
            return list(await session.scalars(stmt))
