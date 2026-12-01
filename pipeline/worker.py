"""Ingest worker: runs the jobs POST /api/ingest queues, one book at a time.

The API stores the upload and enqueues an IngestJobRequest (rag_core.jobs) on
an arq queue in Redis. This worker takes one job at a time, since each one
saturates the CPU while embedding. It runs the same ingest_book() as the CLI
and writes the job's stage and progress to Redis, where GET /api/jobs/{id}
reads them. On success it increments the index epoch, so cached answers from
before the ingest stop matching.

Retries:
- Failing to reach Qdrant is retried, with a growing delay, up to
  INGEST_MAX_TRIES attempts.
- A bad PDF, or a refused index, fails at once.
- If the worker dies mid-job, arq runs the job again.
An attempt is safe to repeat: ingest_book replaces a book's chunks instead of
adding to them.

Run from the project root, with Redis and Qdrant reachable:
    python -m pipeline.worker
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import httpx
from app.config import Settings, get_logger, get_settings
from app.db.engine import Database, create_database
from app.db.repositories import IngestionRunRepository, SourceRepository
from app.services.index_version import chunking_stamp, embedder_stamp
from arq import Retry
from arq.connections import ArqRedis, RedisSettings
from arq.worker import func, run_worker
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from rag_core.jobs import (
    INDEX_EPOCH_KEY,
    INGEST_JOB_FUNCTION,
    JOB_SCHEMA_VERSION,
    IngestJobRequest,
    IngestJobStatus,
    IngestJobStore,
    deserialize_job,
    serialize_job,
)
from sqlalchemy.exc import SQLAlchemyError

logger = get_logger(__name__)

# Seconds before retry N runs: 30, 60, 90, ...
_RETRY_DELAY = 30


class IngestFn(Protocol):
    """pipeline.ingest.ingest_book."""

    def __call__(
        self, pdf_path: str | Path, book_title: str, *, on_stage: Callable[[str, float], None]
    ) -> dict: ...


def is_transient(exc: BaseException) -> bool:
    """True for failures to reach Qdrant (worth retrying), not for bad input."""
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code is not None and exc.status_code >= 500
    return isinstance(
        exc, (ResponseHandlingException, httpx.TransportError, ConnectionError, TimeoutError)
    )


class JobHistory:
    """sources + ingestion_runs rows for each attempt, when the metadata store is configured.

    Best effort: a database outage is logged and never fails the ingest.
    """

    def __init__(self, database: Database | None, settings: Settings) -> None:
        self._sources = SourceRepository(database.sessions) if database else None
        self._runs = IngestionRunRepository(database.sessions) if database else None
        self._config = {**embedder_stamp(settings), **chunking_stamp(settings)}

    async def start(self, request: IngestJobRequest) -> str | None:
        if self._runs is None or self._sources is None or request.source_id is None:
            return None
        try:
            await self._sources.set_status(request.source_id, "ingesting")
            run = await self._runs.start(
                request.source_id, job_id=request.job_id, config=self._config
            )
        except (SQLAlchemyError, OSError, KeyError) as exc:
            self._warn(request, exc)
            return None
        return run.id

    async def finish(
        self, request: IngestJobRequest, run_id: str | None, status: IngestJobStatus
    ) -> None:
        if self._runs is None or self._sources is None or run_id is None:
            return
        succeeded = status.state == "succeeded"
        try:
            await self._runs.finish(
                run_id,
                status="succeeded" if succeeded else "failed",
                chunks_indexed=status.chunks_indexed,
                chunks_skipped_duplicate=status.chunks_skipped_duplicate,
                index_version=status.collection,
                error=status.error,
            )
            if request.source_id is not None:
                await self._sources.set_status(
                    request.source_id, "ingested" if succeeded else "failed"
                )
        except (SQLAlchemyError, OSError, KeyError) as exc:
            self._warn(request, exc)

    @staticmethod
    def _warn(request: IngestJobRequest, exc: BaseException) -> None:
        logger.warning(
            "Ingest history not written (%s: %s).",
            type(exc).__name__,
            exc,
            extra={"request_id": request.job_id},
        )


class IngestJobRunner:
    """Run one queued ingest job and keep its status current."""

    def __init__(
        self,
        *,
        redis: Any,
        settings: Settings,
        ingest: IngestFn,
        history: JobHistory | None = None,
    ) -> None:
        self._redis = redis
        self._jobs = IngestJobStore(redis, settings.ingest_job_ttl_seconds)
        self._upload_dir = settings.ingest_upload_dir
        self._max_tries = settings.ingest_max_tries
        self._ingest = ingest
        self._history = history

    async def run(self, payload: dict[str, Any], attempt: int) -> dict[str, Any]:
        """Ingest the job's book; return a JSON-safe summary (arq keeps it as the result).

        Raises:
            Retry: after a failure to reach Qdrant, while attempts remain.
        """
        request = IngestJobRequest.model_validate(payload)
        log = {"request_id": request.job_id}
        if request.schema_version > JOB_SCHEMA_VERSION:
            return await self._fail(
                request, None, f"job schema {request.schema_version} is newer than this worker"
            )
        path = self._upload_dir / request.file_name
        if not path.is_file():
            return await self._fail(request, None, f"uploaded file {request.file_name} is missing")

        logger.info("Ingest job started: title='%s' attempt=%d", request.title, attempt, extra=log)
        await self._jobs.update(
            request.job_id, state="running", stage="extract", progress=0.0, attempts=attempt
        )
        run_id = await self._history.start(request) if self._history else None
        try:
            summary = await asyncio.to_thread(
                self._ingest, path, request.title, on_stage=self._reporter(request)
            )
        except asyncio.CancelledError:
            # arq's job timeout: the ingest thread cannot be stopped and finishes on its own.
            await self._fail(request, run_id, "timed out (INGEST_JOB_TIMEOUT_SECONDS)")
            raise
        except Exception as exc:  # a background job has no caller: record every failure
            error = f"{type(exc).__name__}: {exc}"
            if is_transient(exc) and attempt < self._max_tries:
                logger.warning(
                    "Ingest attempt %d failed, will retry: %s", attempt, error, extra=log
                )
                status = await self._jobs.update(
                    request.job_id,
                    state="queued",
                    stage="queued",
                    progress=0.0,
                    error=f"attempt {attempt} failed, retrying: {error}",
                )
                if self._history and status:
                    await self._history.finish(
                        request, run_id, status.model_copy(update={"state": "failed"})
                    )
                raise Retry(defer=_RETRY_DELAY * attempt) from exc
            return await self._fail(request, run_id, error)
        if summary.get("status") != "ok":
            return await self._fail(request, run_id, str(summary.get("detail") or "ingest failed"))

        await self._redis.incr(INDEX_EPOCH_KEY)
        status = await self._jobs.update(
            request.job_id,
            state="succeeded",
            stage="done",
            progress=1.0,
            error=None,
            chunks_indexed=summary.get("chunks_indexed"),
            chunks_skipped_duplicate=summary.get("chunks_skipped_duplicate"),
            collection=summary.get("collection"),
        )
        await self._jobs.release_file(request.content_hash, request.job_id)
        if self._history and status:
            await self._history.finish(request, run_id, status)
        logger.info(
            "Ingest job succeeded: title='%s' chunks=%s build=%s",
            request.title,
            summary.get("chunks_indexed"),
            summary.get("collection"),
            extra=log,
        )
        return {"state": "succeeded", "chunks_indexed": summary.get("chunks_indexed")}

    def _reporter(self, request: IngestJobRequest) -> Callable[[str, float], None]:
        """A stage callback for the ingest thread that writes progress on this event loop."""
        loop = asyncio.get_running_loop()

        def report(stage: str, progress: float) -> None:
            update = self._jobs.update(request.job_id, stage=stage, progress=progress)
            try:
                asyncio.run_coroutine_threadsafe(update, loop).result(timeout=10)
            except Exception as exc:  # progress is informational; never stop the ingest for it
                logger.warning(
                    "Progress not recorded (%s): %s",
                    stage,
                    exc,
                    extra={"request_id": request.job_id},
                )

        return report

    async def _fail(
        self, request: IngestJobRequest, run_id: str | None, error: str
    ) -> dict[str, Any]:
        logger.error("Ingest job failed: %s", error, extra={"request_id": request.job_id})
        status = await self._jobs.update(request.job_id, state="failed", error=error)
        await self._jobs.release_file(request.content_hash, request.job_id)
        if self._history and status:
            await self._history.finish(request, run_id, status)
        return {"state": "failed", "error": error}


# ---------------------------------------------------------------------------
# arq wiring
# ---------------------------------------------------------------------------


async def ingest_document(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """The arq job function (registered as rag_core.jobs.INGEST_JOB_FUNCTION)."""
    runner: IngestJobRunner = ctx["runner"]
    return await runner.run(payload, ctx["job_try"])


async def _startup(ctx: dict[str, Any]) -> None:
    from pipeline.ingest import ingest_book  # torch and the models load in the worker only

    settings = get_settings()
    database = create_database(settings)
    ctx["database"] = database
    ctx["runner"] = IngestJobRunner(
        redis=ctx["redis"],
        settings=settings,
        ingest=ingest_book,
        history=JobHistory(database, settings),
    )
    logger.info(
        "Ingest worker ready: queue=%s uploads=%s",
        settings.ingest_queue_name,
        settings.ingest_upload_dir,
    )


async def _shutdown(ctx: dict[str, Any]) -> None:
    if ctx.get("database") is not None:
        await ctx["database"].aclose()


def worker_settings(settings: Settings, redis_pool: ArqRedis | None = None) -> dict[str, Any]:
    """arq Worker arguments from *settings* (tests pass their own *redis_pool*)."""
    return {
        "functions": [
            func(
                ingest_document,
                name=INGEST_JOB_FUNCTION,
                max_tries=settings.ingest_max_tries,
                timeout=settings.ingest_job_timeout_seconds,
            )
        ],
        "redis_settings": RedisSettings.from_dsn(settings.redis_url),
        "redis_pool": redis_pool,
        "queue_name": settings.ingest_queue_name,
        "max_jobs": 1,  # one book at a time: each saturates the CPU
        "job_serializer": serialize_job,
        "job_deserializer": deserialize_job,
        "keep_result": 3600,
        "on_startup": _startup,
        "on_shutdown": _shutdown,
    }


def main() -> None:
    run_worker(worker_settings(get_settings()))


if __name__ == "__main__":
    main()
