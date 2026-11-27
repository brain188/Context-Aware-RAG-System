"""feedback: readers' thumbs up/down on answers."""

from sqlalchemy import select

from app.db.engine import SessionFactory
from app.db.orm import Feedback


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
