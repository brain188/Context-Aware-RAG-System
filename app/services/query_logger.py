"""One structured record per query: a rotated JSONL file, and Postgres when configured.

Records hold enough to reproduce what was retrieved and why (chunk ids and
scores, grade, versions, timings, LLM tokens, the answer) but never chunk text
or secrets. Session ids are hashed. Failed and "not covered" queries feed the
eval set (`python -m evaluation.worst_queries`).

Writing a record never blocks or fails the query: the JSONL write is a local
append, and the database write is queued for a background task.
"""

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from typing import Protocol

from pydantic import BaseModel, Field

from app.config import Settings, get_logger
from app.llm.usage import ModelUsage

logger = get_logger(__name__)


class RetrievedRef(BaseModel):
    """A chunk id with the score a stage gave it."""

    chunk_id: str
    score: float


class SearchRetry(BaseModel):
    """One rewrite-and-retrieve attempt after an ambiguous grade."""

    query: str
    grade: str
    adopted: bool


class QueryLogRecord(BaseModel):
    """Everything about one query, written once at the end of the pipeline."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    request_id: str
    session_hash: str | None = None
    question: str
    standalone_question: str | None = None
    filters: dict | None = None
    route: str | None = None
    route_reason: str | None = None
    cache_hit: bool = False
    cache_similarity: float | None = None
    # exact | verified (hits) | rejected | failed (misses); None when no candidate
    cache_match: str | None = None
    retrieved: list[RetrievedRef] = Field(default_factory=list)
    reranked: list[RetrievedRef] = Field(default_factory=list)
    grade: str | None = None
    grade_reason: str | None = None
    # chunk_id → relevant | partial | irrelevant, from the grader, for the reranked chunks.
    grade_relevance: dict[str, str] = Field(default_factory=dict)
    search_retries: list[SearchRetry] = Field(default_factory=list)
    # The search query the answer's chunks came from, when a rewrite was adopted.
    search_query: str | None = None
    retried_without_filters: bool = False
    # Chunk ids behind each answer source, in reading order (hit + neighbours), and their
    # estimated tokens; empty when context expansion is off or nothing was generated.
    context_chunks: list[list[str]] = Field(default_factory=list)
    context_tokens: int | None = None
    grounding: str | None = None  # output guard verdict
    # The grounding check (Verification without request_id); None when it did not run.
    verification: dict | None = None
    status: str = "incomplete"  # answered | low_confidence | not_covered | error | cancelled
    citations: list[str] = Field(default_factory=list)  # cited chunk ids
    answer: str | None = None  # the text the reader got, notes included
    latency_ms: dict[str, float] = Field(default_factory=dict)
    index_version: str | None = None
    # The index build (Qdrant collection, e.g. chunks_v2) that answered; joins index_versions.
    index_collection: str | None = None
    prompt_version: str
    model: str
    # Calls and tokens per model over every LLM call of the query (follow-up rewrite,
    # cache check, grading, search rewrite, answer).
    llm_usage: dict[str, ModelUsage] = Field(default_factory=dict)
    error: str | None = None


def hash_session_id(session_id: str | None) -> str | None:
    """Stable, non-reversible session identifier for logs."""
    if session_id is None:
        return None
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]


class QueryLogSink(Protocol):
    """Destination for query records. write() must return quickly and never raise."""

    def write(self, record: QueryLogRecord) -> None: ...

    async def aclose(self) -> None: ...


class JsonlQueryLog:
    """Append records as JSON lines, rotating by size."""

    def __init__(self, settings: Settings) -> None:
        settings.query_log_path.parent.mkdir(parents=True, exist_ok=True)
        # The handler gives us size-based rotation and a write lock; delay=True
        # defers opening the file until the first record.
        self._handler = RotatingFileHandler(
            settings.query_log_path,
            maxBytes=settings.query_log_max_bytes,
            backupCount=settings.query_log_backup_count,
            encoding="utf-8",
            delay=True,
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))

    def write(self, record: QueryLogRecord) -> None:
        """Append one record as a single JSON line."""
        self._handler.handle(logging.makeLogRecord({"msg": record.model_dump_json()}))

    def close(self) -> None:
        """Flush and close the file."""
        self._handler.close()

    async def aclose(self) -> None:
        self.close()


class QueryLogStore(Protocol):
    """Where DatabaseQueryLog saves records (app.db.repositories.QueryLogRepository)."""

    async def add(self, record: QueryLogRecord) -> None: ...


class DatabaseQueryLog:
    """Save records to the database from one background task.

    write() only puts the record on a bounded queue, so a slow or unreachable
    database delays rows and never the answer. A failed save is logged and the
    record skipped; when the queue is full, new records are dropped with a
    warning. Either way the record is still in the JSONL file.
    """

    def __init__(self, store: QueryLogStore, settings: Settings) -> None:
        self._store = store
        self._max_queue = settings.query_log_db_queue_size
        # Bounds the wait for queued rows at shutdown.
        self._drain_timeout = settings.database_timeout_seconds
        self._queue: asyncio.Queue[QueryLogRecord] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self.dropped = 0  # records that never reached the queue

    def write(self, record: QueryLogRecord) -> None:
        """Queue *record* for saving; returns at once."""
        extra = {"request_id": record.request_id}
        if self._closed:
            self._drop("the writer is closed", extra)
            return
        try:
            queue = self._start()
        except RuntimeError:  # no running event loop (called from sync code)
            self._drop("no event loop is running", extra)
            return
        try:
            queue.put_nowait(record)
        except asyncio.QueueFull:
            self._drop(f"{self._max_queue} records are already waiting", extra)

    async def flush(self) -> None:
        """Wait until every queued record has been saved or has failed."""
        if self._queue is not None:
            await self._queue.join()

    async def aclose(self) -> None:
        """Save what is queued (up to the timeout), then stop the background task."""
        self._closed = True
        if self._worker is None:
            return
        try:
            await asyncio.wait_for(self.flush(), timeout=self._drain_timeout)
        except TimeoutError:
            logger.warning(
                "Query log: %d records not saved to the database at shutdown.",
                self._queue.qsize() if self._queue else 0,
            )
        self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass

    def _start(self) -> asyncio.Queue[QueryLogRecord]:
        """Create the queue and the worker on first use, on the running loop.

        Raises:
            RuntimeError: if no event loop is running.
        """
        # A finished worker means its event loop is gone (e.g. tests with one loop each).
        if self._queue is None or self._worker is None or self._worker.done():
            loop = asyncio.get_running_loop()
            self._queue = asyncio.Queue(maxsize=self._max_queue)
            self._worker = loop.create_task(self._save_forever(self._queue))
        return self._queue

    async def _save_forever(self, queue: asyncio.Queue[QueryLogRecord]) -> None:
        while True:
            record = await queue.get()
            try:
                await self._store.add(record)
            except Exception as exc:
                # No caller to raise to, and one bad row must not stop the writer.
                logger.error(
                    "Query log record not saved to the database: %s: %s",
                    type(exc).__name__,
                    exc,
                    extra={"request_id": record.request_id},
                )
            finally:
                queue.task_done()

    def _drop(self, reason: str, extra: dict[str, str]) -> None:
        self.dropped += 1
        logger.warning(
            "Query log record not queued for the database (%s); it is in the JSONL file only.",
            reason,
            extra=extra,
        )


class FanoutQueryLog:
    """Write each record to several sinks; one sink failing never affects the others."""

    def __init__(self, *sinks: QueryLogSink) -> None:
        self._sinks = sinks

    def write(self, record: QueryLogRecord) -> None:
        for sink in self._sinks:
            try:
                sink.write(record)
            except Exception as exc:
                logger.error(
                    "Query log sink %s failed: %s: %s",
                    type(sink).__name__,
                    type(exc).__name__,
                    exc,
                    extra={"request_id": record.request_id},
                )

    async def aclose(self) -> None:
        for sink in self._sinks:
            await sink.aclose()
