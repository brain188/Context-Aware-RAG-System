"""query_logs: one row per query, and the worst-scored queries for the eval set."""

from datetime import datetime

from sqlalchemy import case, func, select

from app.db.engine import SessionFactory
from app.db.orm import Feedback, QueryLog
from app.services.query_logger import QueryLogRecord

# Most to least in need of a look. Errors (provider outages) and cancellations (the
# reader left) say nothing about retrieval quality, so worst() leaves them out.
_STATUS_SEVERITY = {"not_covered": 0, "low_confidence": 1, "answered": 2}


def row_from_record(record: QueryLogRecord) -> QueryLog:
    """Map a pipeline record onto a query_logs row."""
    usage = record.llm_usage.values()
    return QueryLog(
        request_id=record.request_id,
        created_at=datetime.fromisoformat(record.timestamp),
        session_hash=record.session_hash,
        question=record.question,
        standalone_question=record.standalone_question,
        search_query=record.search_query,
        filters=record.filters,
        route=record.route,
        route_reason=record.route_reason,
        cache_hit=record.cache_hit,
        cache_similarity=record.cache_similarity,
        cache_match=record.cache_match,
        retrieved=[ref.model_dump() for ref in record.retrieved],
        reranked=[ref.model_dump() for ref in record.reranked],
        top_score=max((ref.score for ref in record.reranked), default=None),
        grade=record.grade,
        grade_reason=record.grade_reason,
        grade_relevance=record.grade_relevance,
        search_retries=[retry.model_dump() for retry in record.search_retries],
        retried_without_filters=record.retried_without_filters,
        context_chunks=record.context_chunks,
        context_tokens=record.context_tokens,
        grounding=record.grounding,
        verification=record.verification,
        unsupported_ratio=(
            (record.verification or {}).get("unsupported_ratio")
            if (record.verification or {}).get("state") == "verified"
            else None
        ),
        status=record.status,
        answer=record.answer,
        citations=record.citations,
        latency_ms=record.latency_ms,
        total_latency_ms=record.latency_ms.get("total"),
        index_version=record.index_version,
        index_collection=record.index_collection,
        prompt_version=record.prompt_version,
        model=record.model,
        llm_calls=sum(u.calls for u in usage),
        input_tokens=sum(u.input_tokens for u in usage),
        output_tokens=sum(u.output_tokens for u in usage),
        llm_usage={model: u.model_dump() for model, u in record.llm_usage.items()},
        error=record.error,
    )


class QueryLogRepository:
    """Write and read query_logs rows."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    async def add(self, record: QueryLogRecord) -> None:
        """Insert *record* as one row.

        Raises:
            sqlalchemy.exc.IntegrityError: if a row with this request_id exists.
            sqlalchemy.exc.SQLAlchemyError, OSError: if the database is unreachable.
        """
        async with self._sessions.begin() as session:
            session.add(row_from_record(record))

    async def get(self, request_id: str) -> QueryLog | None:
        """The row for *request_id*, if it was written."""
        async with self._sessions() as session:
            return await session.scalar(select(QueryLog).where(QueryLog.request_id == request_id))

    async def worst(self, limit: int = 20) -> list[tuple[QueryLog, int | None]]:
        """The *limit* queries most worth adding to the eval set, worst first.

        Order: thumbs-down feedback first and thumbs-up last; then "not covered",
        "low confidence", answered; then the lowest top rerank score (cache hits,
        which have none, last); newest first on ties. Errors and cancelled queries
        are left out. Each row comes with its feedback rating: -1, 1, or None.
        """
        # One rating per query; any thumbs-down wins over a thumbs-up.
        ratings = (
            select(Feedback.request_id, func.min(Feedback.rating).label("rating"))
            .group_by(Feedback.request_id)
            .subquery()
        )
        severity = case(_STATUS_SEVERITY, value=QueryLog.status, else_=len(_STATUS_SEVERITY))
        stmt = (
            select(QueryLog, ratings.c.rating)
            .outerjoin(ratings, ratings.c.request_id == QueryLog.request_id)
            .where(QueryLog.status.in_(list(_STATUS_SEVERITY)))
            .order_by(
                func.coalesce(ratings.c.rating, 0),
                severity,
                QueryLog.top_score.asc().nulls_last(),
                QueryLog.created_at.desc(),
            )
            .limit(limit)
        )
        async with self._sessions() as session:
            rows = await session.execute(stmt)
            return [(row[0], row[1]) for row in rows]
