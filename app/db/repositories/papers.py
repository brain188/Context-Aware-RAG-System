"""papers: the arXiv catalog, one row per paper version a sync has fetched."""

from datetime import datetime, timezone
from typing import Any

from rag_core.papers import PaperMetadata
from sqlalchemy import func, select

from app.db.engine import SessionFactory
from app.db.orm import Paper

# Fields copied from a fetched PaperMetadata onto its row.
_FETCHED = (
    "title",
    "authors",
    "abstract",
    "categories",
    "published_at",
    "updated_at",
    "doi",
    "comment",
    "journal_ref",
)


class PaperRepository:
    """Store fetched papers, deduplicated on (arxiv_id, version)."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def upsert_many(self, papers: list[PaperMetadata]) -> tuple[int, int]:
        """Insert new paper versions and refresh known ones; return (added, updated).

        A known version keeps its license unless the fetch brings one, and keeps what
        library ingest recorded (source, references).
        """
        added = updated = 0
        unique = {(p.arxiv_id, p.version): p for p in papers}
        async with self._sessions.begin() as session:
            for (arxiv_id, version), paper in unique.items():
                row = await session.scalar(
                    select(Paper).where(Paper.arxiv_id == arxiv_id, Paper.version == version)
                )
                if row is None:
                    row = Paper(arxiv_id=arxiv_id, version=version)
                    session.add(row)
                    added += 1
                else:
                    updated += 1
                for field in _FETCHED:
                    setattr(row, field, getattr(paper, field))
                row.primary_category = paper.categories[0] if paper.categories else None
                if paper.license is not None:
                    row.license = paper.license
                row.fetched_at = datetime.now(timezone.utc)
        return added, updated

    async def mark_in_library(
        self,
        paper: PaperMetadata,
        *,
        source_id: str | None,
        references: list[str],
        cited_arxiv_ids: list[str],
    ) -> None:
        """Record that *paper*'s full text is indexed, with its license and references."""
        await self.upsert_many([paper])
        async with self._sessions.begin() as session:
            row = await session.scalar(
                select(Paper).where(
                    Paper.arxiv_id == paper.arxiv_id, Paper.version == paper.version
                )
            )
            assert row is not None  # upserted above
            row.source_id = source_id
            row.license = paper.license
            row.reference_list = references
            row.cited_arxiv_ids = cited_arxiv_ids

    async def get(self, arxiv_id: str, version: int | None = None) -> Paper | None:
        """The given version of a paper, else its latest version; None if never fetched."""
        stmt = select(Paper).where(Paper.arxiv_id == arxiv_id)
        if version is not None:
            stmt = stmt.where(Paper.version == version)
        async with self._sessions() as session:
            return await session.scalar(stmt.order_by(Paper.version.desc()).limit(1))

    async def recent(
        self, *, category: str | None = None, since: datetime | None = None, limit: int = 100
    ) -> list[Paper]:
        """Paper versions, newest submissions first (the candidate pool), optionally only
        those whose primary category is *category*."""
        stmt = select(Paper)
        if category is not None:
            stmt = stmt.where(Paper.primary_category == category)
        if since is not None:
            stmt = stmt.where(Paper.published_at >= since)
        stmt = stmt.order_by(Paper.published_at.desc(), Paper.version.desc()).limit(limit)
        async with self._sessions() as session:
            return list(await session.scalars(stmt))

    async def count(self) -> int:
        async with self._sessions() as session:
            return int(await session.scalar(select(func.count()).select_from(Paper)) or 0)

    @staticmethod
    def as_metadata(row: Paper) -> PaperMetadata:
        fields: dict[str, Any] = {f: getattr(row, f) for f in _FETCHED}
        return PaperMetadata(
            arxiv_id=row.arxiv_id, version=row.version, license=row.license, **fields
        )
