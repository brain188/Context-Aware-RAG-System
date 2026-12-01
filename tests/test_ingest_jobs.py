"""Ingest jobs: the shared job contract, upload storage, the worker, and the queue end to end.

Redis is fakeredis; the worker's ingest function is a fake that reports stages
like pipeline.ingest.ingest_book does, so no PDF parsing or model is needed. The
end-to-end test runs a real arq Worker in burst mode against the queue the API
writes to.
"""

import ast
import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest
from arq import Retry
from arq.connections import ArqRedis
from arq.worker import Worker
from fakeredis import FakeAsyncRedis
from qdrant_client.http.exceptions import ResponseHandlingException
from rag_core.jobs import (
    INDEX_EPOCH_KEY,
    IngestJobRequest,
    IngestJobStatus,
    IngestJobStore,
    deserialize_job,
    serialize_job,
)

from app.config import Settings
from app.db.repositories import IngestionRunRepository, SourceRepository
from app.dependencies import build_ingest_queue
from app.errors import IngestRequestError
from app.services.index_version import IndexVersionProvider
from app.services.library import LibraryCatalog
from app.services.uploads import LocalUploadStore
from conftest import make_settings, metadata_store, seeded_qdrant
from pipeline.worker import IngestJobRunner, JobHistory, is_transient, worker_settings

_ROOT = Path(__file__).resolve().parent.parent
PDF = b"%PDF-1.4 the book"


class _Upload:
    """An UploadFile stand-in that hands its bytes over in small reads."""

    def __init__(self, data: bytes, step: int = 4) -> None:
        self._data, self._step, self._at = data, step, 0

    async def read(self, size: int = -1) -> bytes:
        block = self._data[self._at : self._at + self._step]
        self._at += len(block)
        return block


class FakeIngest:
    """Reports every stage, then returns *summary* (or raises *error*)."""

    def __init__(self, error: BaseException | None = None, status: str = "ok") -> None:
        self.error, self.status = error, status
        self.stages: list[tuple[str, float]] = []
        self.calls = 0

    def __call__(self, pdf_path: Path, title: str, *, on_stage: Any) -> dict[str, Any]:
        self.calls += 1
        for stage, progress in (("extract", 0.0), ("embed", 0.5), ("upload", 0.9)):
            on_stage(stage, progress)
            self.stages.append((stage, progress))
        if self.error is not None:
            raise self.error
        return {
            "status": self.status,
            "detail": "No chunks produced" if self.status != "ok" else None,
            "chunks_indexed": 7,
            "chunks_skipped_duplicate": 1,
            "collection": "chunks_v1",
        }


@pytest.fixture
def redis() -> FakeAsyncRedis:
    return FakeAsyncRedis()


async def _queued(
    settings: Settings, redis: FakeAsyncRedis, source_id: str | None = None
) -> IngestJobRequest:
    """What the API does before the worker runs: file stored, status queued."""
    stored = await LocalUploadStore(settings.ingest_upload_dir, 1 << 20).save(_Upload(PDF))
    request = IngestJobRequest(
        job_id="job-1",
        title="New Book",
        file_name=stored.name,
        content_hash=stored.sha256,
        source_id=source_id,
    )
    store = IngestJobStore(redis, settings.ingest_job_ttl_seconds)
    await store.put(
        IngestJobStatus(
            job_id="job-1",
            title="New Book",
            file_name=stored.name,
            content_hash=stored.sha256,
            source_id=source_id,
        )
    )
    await store.claim_file(stored.sha256, "job-1")
    return request


def _runner(settings: Settings, redis: FakeAsyncRedis, ingest: FakeIngest, **kw: Any):
    return IngestJobRunner(redis=redis, settings=settings, ingest=ingest, **kw)


class TestJobStore:
    @pytest.mark.asyncio
    async def test_one_job_holds_a_file_at_a_time(self, redis: FakeAsyncRedis) -> None:
        store = IngestJobStore(redis, 60)
        assert await store.claim_file("h", "a") is None
        assert await store.claim_file("h", "b") == "a"
        await store.release_file("h", "b")  # not b's to release
        assert await store.claim_file("h", "c") == "a"
        await store.release_file("h", "a")
        assert await store.claim_file("h", "c") is None

    @pytest.mark.asyncio
    async def test_update_of_an_expired_job_is_none(self, redis: FakeAsyncRedis) -> None:
        assert await IngestJobStore(redis, 60).update("gone", state="failed") is None

    def test_jobs_cross_the_queue_as_json(self) -> None:
        payload = {"f": "ingest_document", "a": [{"job_id": "j"}], "t": 1}
        assert serialize_job(payload).startswith(b"{")
        assert deserialize_job(serialize_job(payload)) == payload


class TestUploadStore:
    @pytest.mark.asyncio
    async def test_files_are_named_by_content(self, tmp_path: Path) -> None:
        store = LocalUploadStore(tmp_path, 1 << 20)
        first = await store.save(_Upload(PDF))
        second = await store.save(_Upload(PDF, step=3))
        assert first == second and first.name == hashlib.sha256(PDF).hexdigest() + ".pdf"
        assert [p.name for p in tmp_path.iterdir()] == [first.name]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("data", [b"", b"not a pdf at all"])
    async def test_empty_or_non_pdf_uploads_are_refused(self, tmp_path: Path, data: bytes) -> None:
        with pytest.raises(IngestRequestError):
            await LocalUploadStore(tmp_path, 1 << 20).save(_Upload(data))
        assert list(tmp_path.iterdir()) == []


class TestWorker:
    @pytest.mark.asyncio
    async def test_a_job_runs_to_success_and_moves_the_index_epoch(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        ingest = FakeIngest()
        result = await _runner(settings, redis, ingest).run(request.model_dump(), attempt=1)

        assert result["state"] == "succeeded"
        status = await IngestJobStore(redis, 60).get("job-1")
        assert (status.state, status.stage, status.progress) == ("succeeded", "done", 1.0)
        assert (status.chunks_indexed, status.collection, status.attempts) == (7, "chunks_v1", 1)
        assert [s for s, _ in ingest.stages] == ["extract", "embed", "upload"]
        assert int(await redis.get(INDEX_EPOCH_KEY)) == 1
        assert await IngestJobStore(redis, 60).claim_file(request.content_hash, "next") is None

    @pytest.mark.asyncio
    async def test_progress_is_visible_while_the_ingest_runs(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        store = IngestJobStore(redis, 60)
        loop = asyncio.get_running_loop()
        seen: list[tuple[str, str, float]] = []

        class Watching(FakeIngest):
            def __call__(self, pdf_path: Path, title: str, *, on_stage: Any) -> dict[str, Any]:
                on_stage("embed", 0.5)
                status = asyncio.run_coroutine_threadsafe(store.get("job-1"), loop).result()
                seen.append((status.state, status.stage, status.progress))
                return super().__call__(pdf_path, title, on_stage=on_stage)

        await _runner(settings, redis, Watching()).run(request.model_dump(), attempt=1)
        assert seen == [("running", "embed", 0.5)]

    @pytest.mark.asyncio
    async def test_a_bad_book_fails_at_once_without_a_retry(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        ingest = FakeIngest(error=ValueError("not a real PDF"))
        result = await _runner(settings, redis, ingest).run(request.model_dump(), attempt=1)

        assert result["state"] == "failed"
        status = await IngestJobStore(redis, 60).get("job-1")
        assert status.state == "failed" and "not a real PDF" in status.error
        assert await redis.get(INDEX_EPOCH_KEY) is None
        assert await IngestJobStore(redis, 60).claim_file(request.content_hash, "next") is None

    @pytest.mark.asyncio
    async def test_a_book_with_no_chunks_fails(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        await _runner(settings, redis, FakeIngest(status="error")).run(request.model_dump(), 1)
        status = await IngestJobStore(redis, 60).get("job-1")
        assert status.state == "failed" and status.error == "No chunks produced"

    @pytest.mark.asyncio
    async def test_qdrant_unreachable_is_retried_until_the_last_attempt(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        ingest = FakeIngest(error=ResponseHandlingException(ConnectionError("refused")))
        runner = _runner(settings, redis, ingest)

        with pytest.raises(Retry):
            await runner.run(request.model_dump(), attempt=1)
        status = await IngestJobStore(redis, 60).get("job-1")
        assert status.state == "queued" and "retrying" in status.error

        last = await runner.run(request.model_dump(), attempt=settings.ingest_max_tries)
        assert last["state"] == "failed"

    @pytest.mark.asyncio
    async def test_a_missing_upload_fails_the_job(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        (settings.ingest_upload_dir / request.file_name).unlink()
        ingest = FakeIngest()
        await _runner(settings, redis, ingest).run(request.model_dump(), attempt=1)
        assert ingest.calls == 0
        assert "missing" in (await IngestJobStore(redis, 60).get("job-1")).error

    @pytest.mark.asyncio
    async def test_a_newer_job_schema_is_refused(
        self, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        request = await _queued(settings, redis)
        payload = {**request.model_dump(), "schema_version": 99}
        result = await _runner(settings, redis, FakeIngest()).run(payload, attempt=1)
        assert result["state"] == "failed" and "newer" in result["error"]

    def test_only_connection_failures_count_as_transient(self) -> None:
        assert is_transient(ResponseHandlingException(ConnectionError()))
        assert is_transient(TimeoutError())
        assert not is_transient(ValueError("bad pdf"))

    @pytest.mark.asyncio
    async def test_each_attempt_is_recorded_in_postgres(
        self, tmp_path: Path, settings: Settings, redis: FakeAsyncRedis
    ) -> None:
        database = await metadata_store(tmp_path / "meta.db", settings)
        sources = SourceRepository(database.sessions)
        source = await sources.upsert(type="book", title="New Book", uri="x", content_hash="h")
        request = await _queued(settings, redis, source_id=source.id)

        history = JobHistory(database, settings)
        await _runner(settings, redis, FakeIngest(), history=history).run(request.model_dump(), 1)

        [run] = await IngestionRunRepository(database.sessions).for_source(source.id)
        assert (run.status, run.job_id, run.chunks_indexed) == ("succeeded", "job-1", 7)
        assert run.config["chunk_max_tokens"] == settings.chunk_max_tokens
        assert (await sources.get(source.id)).status == "ingested"
        await database.aclose()


@pytest.mark.asyncio
async def test_the_index_version_moves_with_each_ingest(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    redis = FakeAsyncRedis()
    provider = IndexVersionProvider(await seeded_qdrant(settings), settings, redis)
    before = await provider.current()
    await redis.incr(INDEX_EPOCH_KEY)
    assert await provider.current() != before  # same chunks, yet cached answers stop matching


@pytest.mark.asyncio
async def test_an_upload_is_queued_then_run_by_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole path: the API's queue -> Redis -> an arq worker -> status succeeded."""

    async def no_server_info(*args: Any) -> None:  # fakeredis has no INFO command
        return None

    monkeypatch.setattr("arq.worker.log_redis_info", no_server_info)
    settings = make_settings(tmp_path)
    redis = FakeAsyncRedis()
    catalog = LibraryCatalog(await seeded_qdrant(settings), settings)
    queue = build_ingest_queue(settings, redis, catalog, None)
    queued = await queue.submit(_Upload(PDF), "New Book", False, "req-1")
    assert queued.state == "queued"

    ingest = FakeIngest()

    async def startup(ctx: dict[str, Any]) -> None:
        ctx["runner"] = IngestJobRunner(redis=ctx["redis"], settings=settings, ingest=ingest)

    pool = ArqRedis(
        redis.connection_pool, job_serializer=serialize_job, job_deserializer=deserialize_job
    )
    options = {
        **worker_settings(settings, redis_pool=pool),
        "on_startup": startup,
        "on_shutdown": None,
        "burst": True,
        "poll_delay": 0.01,
        "handle_signals": False,
    }
    options.pop("redis_settings")
    worker = Worker(**options)
    await worker.async_run()  # burst mode: returns once the queue is empty

    done = await queue.get(queued.job_id)
    assert done.state == "succeeded" and done.chunks_indexed == 7
    assert ingest.calls == 1 and worker.jobs_complete == 1


def test_the_app_never_imports_the_pipeline() -> None:
    """The API deploys without pipeline/ (and its torch-heavy dependencies)."""
    offenders = []
    for path in (_ROOT / "app").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path.name}: {n}" for n in names if n.split(".")[0] == "pipeline"]
    assert offenders == []
