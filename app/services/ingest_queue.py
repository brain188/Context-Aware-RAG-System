"""Queue book uploads for the ingest worker; report job status.

POST /api/ingest only stores the file, records it, and queues a job, so it
returns as soon as the upload has arrived, however long the book takes to
ingest. pipeline/worker.py runs the job and writes its progress to Redis, where
GET /api/jobs/{id} reads it. The app never imports pipeline/: the contract
between them is rag_core.jobs.
"""

import uuid

from arq.connections import ArqRedis
from rag_core.jobs import (
    INGEST_JOB_FUNCTION,
    IngestJobRequest,
    IngestJobStatus,
    IngestJobStore,
)
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_logger
from app.db.repositories import SourceRepository
from app.errors import IngestConflictError, IngestRequestError, IngestUnavailableError
from app.services.library import LibraryCatalog
from app.services.uploads import LocalUploadStore, ReadableUpload

logger = get_logger(__name__)


class IngestQueue:
    """Accept uploads and hand them to the worker through the arq queue."""

    def __init__(
        self,
        *,
        uploads: LocalUploadStore,
        jobs: IngestJobStore,
        queue: ArqRedis,
        catalog: LibraryCatalog,
        settings: Settings,
        sources: SourceRepository | None = None,
    ) -> None:
        self._uploads = uploads
        self._jobs = jobs
        self._queue = queue
        self._catalog = catalog
        self._sources = sources
        self._queue_name = settings.ingest_queue_name
        self._ttl = settings.ingest_job_ttl_seconds

    async def submit(
        self, upload: ReadableUpload, title: str, force: bool, request_id: str
    ) -> IngestJobStatus:
        """Store *upload* and queue it for ingest as *title*; return the job's status.

        Uploading a file whose job is still queued or running returns that job.

        Raises:
            IngestRequestError: blank title, empty file, or not a PDF.
            UploadTooLargeError: over INGEST_MAX_UPLOAD_MB.
            IngestConflictError: the title or file is indexed and *force* is false.
            IngestUnavailableError: Redis (the queue) cannot be reached.
            RetrievalError: Qdrant cannot be asked whether the book is indexed.
        """
        title = title.strip()
        if not title:
            raise IngestRequestError("A title is required.")
        stored = await self._uploads.save(upload)
        path = str(self._uploads.path(stored.name).resolve())
        log = {"request_id": request_id}
        if not force and await self._already_indexed(path, title, request_id):
            raise IngestConflictError(
                f"'{title}' is already indexed; set force_reingest to replace it."
            )
        status = IngestJobStatus(
            job_id=f"ingest-{uuid.uuid4().hex}",
            title=title,
            file_name=stored.name,
            content_hash=stored.sha256,
        )
        try:
            holder = await self._jobs.claim_file(stored.sha256, status.job_id)
            if holder is not None:
                existing = await self._jobs.get(holder)
                if existing is not None and not existing.finished:
                    logger.info(
                        "Ingest of this file is already %s: job=%s",
                        existing.state,
                        holder,
                        extra=log,
                    )
                    return existing
                await self._jobs.take_over_file(stored.sha256, status.job_id)
            status.source_id = await self._register_source(title, path, stored.sha256, request_id)
            await self._jobs.put(status)
            payload = IngestJobRequest(
                job_id=status.job_id,
                title=title,
                file_name=stored.name,
                content_hash=stored.sha256,
                source_id=status.source_id,
            )
            await self._queue.enqueue_job(
                INGEST_JOB_FUNCTION,
                payload.model_dump(mode="json"),
                _job_id=status.job_id,
                _queue_name=self._queue_name,
                _expires=self._ttl,  # a job still waits after a long worker outage
            )
        except RedisError as exc:
            raise IngestUnavailableError(f"The ingest queue is unavailable: {exc}") from exc
        logger.info(
            "Ingest queued: job=%s title='%s' size=%d bytes",
            status.job_id,
            title,
            stored.size,
            extra=log,
        )
        return status

    async def get(self, job_id: str) -> IngestJobStatus | None:
        """The job's status, or None once it expired (INGEST_JOB_TTL_SECONDS) or never was.

        Raises:
            IngestUnavailableError: Redis cannot be reached.
        """
        try:
            return await self._jobs.get(job_id)
        except RedisError as exc:
            raise IngestUnavailableError(f"The ingest queue is unavailable: {exc}") from exc

    async def _already_indexed(self, path: str, title: str, request_id: str) -> bool:
        return await self._catalog.has_source(path) or title in await self._catalog.titles(
            request_id
        )

    async def _register_source(
        self, title: str, path: str, content_hash: str, request_id: str
    ) -> str | None:
        """The sources row for this file, when the metadata store is configured and up."""
        if self._sources is None:
            return None
        try:
            source = await self._sources.upsert(
                type="book", title=title, uri=path, content_hash=content_hash
            )
            await self._sources.set_status(source.id, "pending")
        except (SQLAlchemyError, OSError) as exc:
            # The queue does not need the row; the job runs without its history.
            logger.warning(
                "sources row not written (%s: %s); queuing anyway.",
                type(exc).__name__,
                exc,
                extra={"request_id": request_id},
            )
            return None
        return source.id
