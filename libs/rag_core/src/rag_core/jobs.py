"""What an ingest job is: queued by the API, run by the worker, polled by clients.

Flow: POST /api/ingest stores the upload, writes a "queued" IngestJobStatus and
enqueues INGEST_JOB_FUNCTION with an IngestJobRequest on the arq queue. The
worker (pipeline/worker.py) runs it and updates the status at every stage;
GET /api/jobs/{job_id} reads it. Both sides go through IngestJobStore, so the
Redis keys and the JSON shape are defined once, here.
"""

import json
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

# Bump when IngestJobRequest changes; the worker refuses requests newer than it knows.
JOB_SCHEMA_VERSION = 1
# The arq function name the worker registers and the API enqueues.
INGEST_JOB_FUNCTION = "ingest_document"
# Incremented after every successful ingest. The API puts it in the index version, so
# answers cached before a book was (re-)ingested stop matching.
INDEX_EPOCH_KEY = "rag:index:epoch"

JobState = Literal["queued", "running", "succeeded", "failed"]
# In order. "embed" is the long one; its progress advances per batch of chunks.
JobStage = Literal[
    "queued", "extract", "structure", "chunk", "dedup", "embed", "upload", "finalize", "done"
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def serialize_job(value: Any) -> bytes:
    """arq job (de)serializer for both sides: JSON, not arq's default pickle, so a queue
    entry is readable and loading one can never run code."""
    return json.dumps(value).encode()


def deserialize_job(raw: bytes) -> Any:
    return json.loads(raw)


class IngestJobRequest(BaseModel):
    """The job payload the API enqueues for the worker."""

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    title: str
    # The stored upload's name inside INGEST_UPLOAD_DIR (each side resolves the folder
    # from its own settings, so the API and the worker can run in different containers).
    file_name: str
    content_hash: str  # sha256 of the file
    source_id: str | None = None  # sources row, when the metadata store is configured


class IngestJobStatus(BaseModel):
    """Where a job is; what GET /api/jobs/{job_id} returns."""

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    title: str
    file_name: str
    content_hash: str
    source_id: str | None = None
    state: JobState = "queued"
    stage: JobStage = "queued"
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    attempts: int = 0
    error: str | None = None
    chunks_indexed: int | None = None
    chunks_skipped_duplicate: int | None = None
    collection: str | None = None  # the index build the book went into
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @property
    def finished(self) -> bool:
        return self.state in ("succeeded", "failed")


class RedisLike(Protocol):
    """The few async Redis commands the store needs (redis.asyncio.Redis, arq's pool)."""

    async def get(self, name: str) -> Any: ...

    async def set(self, name: str, value: Any, ex: int | None = None, nx: bool = False) -> Any: ...

    async def delete(self, *names: str) -> Any: ...


def _text(value: Any) -> str | None:
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


class IngestJobStore:
    """Job statuses in Redis, one JSON value per job, expiring after *ttl_seconds*.

    Only one process writes a job at a time (the API until it is queued, then the
    worker), so read-modify-write updates need no lock.
    """

    def __init__(self, redis: RedisLike, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def job_key(job_id: str) -> str:
        return f"rag:ingest:job:{job_id}"

    @staticmethod
    def file_key(content_hash: str) -> str:
        """Which job is ingesting this file right now (one job per file at a time)."""
        return f"rag:ingest:file:{content_hash}"

    async def put(self, status: IngestJobStatus) -> None:
        await self._redis.set(self.job_key(status.job_id), status.model_dump_json(), ex=self._ttl)

    async def get(self, job_id: str) -> IngestJobStatus | None:
        raw = _text(await self._redis.get(self.job_key(job_id)))
        return None if raw is None else IngestJobStatus.model_validate_json(raw)

    async def update(self, job_id: str, **changes: Any) -> IngestJobStatus | None:
        """Apply *changes* to the stored status; None if the job is unknown (expired)."""
        status = await self.get(job_id)
        if status is None:
            return None
        updated = status.model_copy(update={**changes, "updated_at": _now()})
        await self.put(updated)
        return updated

    async def claim_file(self, content_hash: str, job_id: str) -> str | None:
        """Mark *job_id* as the job for this file; return the job holding it, if another."""
        if await self._redis.set(self.file_key(content_hash), job_id, ex=self._ttl, nx=True):
            return None
        return _text(await self._redis.get(self.file_key(content_hash)))

    async def take_over_file(self, content_hash: str, job_id: str) -> None:
        """Replace a stale claim (its job finished or expired) with *job_id*."""
        await self._redis.set(self.file_key(content_hash), job_id, ex=self._ttl)

    async def release_file(self, content_hash: str, job_id: str) -> None:
        """Drop the claim if *job_id* still holds it."""
        if _text(await self._redis.get(self.file_key(content_hash))) == job_id:
            await self._redis.delete(self.file_key(content_hash))
