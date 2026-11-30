"""index_versions: one row per vector-index build."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, update

from app.db.engine import SessionFactory
from app.db.orm import IndexStatus, IndexVersion


class IndexVersionRepository:
    """Record index builds and which one is live."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def add(
        self,
        *,
        version: str,
        collection: str,
        embedder_model: str,
        embedder_dimension: int,
        chunking_config_hash: str,
        corpus_manifest_hash: str,
        schema_version: int,
        point_count: int | None = None,
        status: IndexStatus = "building",
        config: dict[str, Any] | None = None,
        books: list[dict[str, Any]] | None = None,
    ) -> IndexVersion:
        """Record a new build.

        Raises:
            sqlalchemy.exc.IntegrityError: if *version* is already recorded.
        """
        row = IndexVersion(
            version=version,
            collection=collection,
            embedder_model=embedder_model,
            embedder_dimension=embedder_dimension,
            chunking_config_hash=chunking_config_hash,
            corpus_manifest_hash=corpus_manifest_hash,
            schema_version=schema_version,
            point_count=point_count,
            status=status,
            config=config or {},
            books=books or [],
        )
        async with self._sessions.begin() as session:
            session.add(row)
        return row

    async def upsert(self, version: str, **fields: Any) -> None:
        """Record *version* with *fields* (IndexVersion columns), or update the row it has.

        The index registry mirrors Qdrant here, so the same build can be written again
        after the database was down, or when its status or book list changes.
        """
        async with self._sessions.begin() as session:
            row = await session.scalar(select(IndexVersion).where(IndexVersion.version == version))
            if row is None:
                session.add(IndexVersion(version=version, **fields))
                return
            for name, value in fields.items():
                setattr(row, name, value)

    async def get(self, version: str) -> IndexVersion | None:
        async with self._sessions() as session:
            return await session.scalar(select(IndexVersion).where(IndexVersion.version == version))

    async def active(self) -> IndexVersion | None:
        """The build the app currently serves, if one was promoted."""
        async with self._sessions() as session:
            return await session.scalar(select(IndexVersion).where(IndexVersion.status == "active"))

    async def promote(self, version: str) -> None:
        """Make *version* the active build and retire the previous one, in one transaction.

        Raises:
            KeyError: if *version* is not recorded.
        """
        async with self._sessions.begin() as session:
            row = await session.scalar(select(IndexVersion).where(IndexVersion.version == version))
            if row is None:
                raise KeyError(version)
            await session.execute(
                update(IndexVersion)
                .where(IndexVersion.status == "active", IndexVersion.version != version)
                .values(status="retired")
            )
            row.status = "active"
            row.promoted_at = datetime.now(timezone.utc)
