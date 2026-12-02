"""Readers' verdicts on answers, stored next to the query they judge.

POST /api/feedback carries the answered query's request id, thumbs up or down,
an optional comment, and the citation the reader opened (its chunk id). The
verdict is checked against the query's row in query_logs before it is stored:

- The row is written in the background just after the answer, so a verdict
  can arrive first. It waits up to FEEDBACK_QUERY_WAIT_SECONDS for the row; a
  request id still unknown after that is refused (404). Feedback is only
  useful joined to its query: training data without the question is noise.
- A clicked chunk must be one the answer cited (422).

Rows are append-only: a reader who changes their mind adds a second verdict,
and readers of the table decide how to combine them (QueryLogRepository.worst
lets any thumbs-down win). Docs: docs/adr/0007-feedback-joined-to-query-logs.md.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable

from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_logger
from app.db.engine import Database
from app.db.orm import QueryLog
from app.db.repositories import FeedbackRepository, QueryLogRepository
from app.errors import FeedbackRejectedError, FeedbackUnavailableError, NotFoundError
from app.models import RATING_VALUES, FeedbackReceipt, FeedbackRequest

logger = get_logger(__name__)

# How often a verdict that arrived before its query row looks for it again.
_POLL_SECONDS = 0.2


class FeedbackService:
    """Validate a verdict against its query log row, then store it."""

    def __init__(
        self,
        database: Database | None,
        settings: Settings,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._database = database
        self._wait = settings.feedback_query_wait_seconds
        self._sleep = sleep
        self._clock = clock

    async def submit(self, feedback: FeedbackRequest, request_id: str) -> FeedbackReceipt:
        """Store *feedback*; *request_id* is this HTTP request's own id, for logs.

        Raises:
            FeedbackUnavailableError: if there is no metadata store, or it fails.
            NotFoundError: if no query with that request id was logged.
            FeedbackRejectedError: if the chunk is not one the answer cited.
        """
        if self._database is None:
            raise FeedbackUnavailableError(
                "Feedback is stored in Postgres; set DATABASE_URL and run `make migrate`."
            )
        queries = QueryLogRepository(self._database.sessions)
        try:
            query = await self._find_query(queries, feedback.request_id)
            if query is None:
                raise NotFoundError(
                    f"No logged query with request id '{feedback.request_id}'. Send the "
                    "request_id of an answer this API returned."
                )
            chunk_id = str(feedback.chunk_id) if feedback.chunk_id is not None else None
            if chunk_id is not None and chunk_id not in (query.citations or []):
                raise FeedbackRejectedError(
                    f"Chunk {chunk_id} is not cited in the answer to '{feedback.request_id}'."
                )
            comment = (feedback.comment or "").strip() or None
            row = await FeedbackRepository(self._database.sessions).add(
                feedback.request_id, RATING_VALUES[feedback.rating], comment, chunk_id
            )
        except (SQLAlchemyError, OSError) as exc:
            raise FeedbackUnavailableError(
                f"The metadata store failed ({type(exc).__name__}); the feedback was not saved."
            ) from exc
        logger.info(
            "Feedback stored: query=%s rating=%s chunk=%s comment=%s",
            feedback.request_id,
            feedback.rating,
            chunk_id or "-",
            "yes" if comment else "no",
            extra={"request_id": request_id},
        )
        return FeedbackReceipt(
            feedback_id=row.id,
            request_id=row.request_id,
            rating=feedback.rating,
            comment=row.comment,
            chunk_id=row.chunk_id,
            created_at=row.created_at,
        )

    async def _find_query(self, queries: QueryLogRepository, request_id: str) -> QueryLog | None:
        """The query's row, waiting up to the configured time for it to be written."""
        deadline = self._clock() + self._wait
        while True:
            query = await queries.get(request_id)
            if query is not None or self._clock() >= deadline:
                return query
            await self._sleep(_POLL_SECONDS)
