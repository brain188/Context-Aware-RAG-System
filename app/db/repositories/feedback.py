"""feedback: readers' thumbs up/down on answers, and the same rows joined to their queries."""

from datetime import datetime

from sqlalchemy import select

from app.db.engine import SessionFactory
from app.db.orm import Feedback, QueryLog


class FeedbackRepository:
    """Store and read feedback on answers, by the query's request id."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def add(
        self,
        request_id: str,
        rating: int,
        comment: str | None = None,
        chunk_id: str | None = None,
    ) -> Feedback:
        """Record one verdict on the answer to *request_id*.

        Raises:
            ValueError: if *rating* is not 1 (thumbs up) or -1 (thumbs down).
        """
        if rating not in (1, -1):
            raise ValueError(f"rating must be 1 or -1, got {rating}")
        row = Feedback(request_id=request_id, rating=rating, comment=comment, chunk_id=chunk_id)
        async with self._sessions.begin() as session:
            session.add(row)
        return row

    async def for_request(self, request_id: str) -> list[Feedback]:
        """Every verdict on *request_id*, oldest first."""
        stmt = (
            select(Feedback)
            .where(Feedback.request_id == request_id)
            .order_by(Feedback.created_at, Feedback.id)
        )
        async with self._sessions() as session:
            return list(await session.scalars(stmt))

    async def with_queries(
        self,
        *,
        limit: int = 50,
        rating: int | None = None,
        since: datetime | None = None,
    ) -> list[tuple[Feedback, QueryLog | None]]:
        """Feedback joined to its query log, newest first.

        The query is None for feedback whose query row is missing (it was never written,
        e.g. the database was down when the query ran). *rating* keeps only 1 or -1.
        """
        stmt = select(Feedback, QueryLog).outerjoin(
            QueryLog, QueryLog.request_id == Feedback.request_id
        )
        if rating is not None:
            stmt = stmt.where(Feedback.rating == rating)
        if since is not None:
            stmt = stmt.where(Feedback.created_at >= since)
        stmt = stmt.order_by(Feedback.created_at.desc(), Feedback.id.desc()).limit(limit)
        async with self._sessions() as session:
            rows = await session.execute(stmt)
            return [(row[0], row[1]) for row in rows]
