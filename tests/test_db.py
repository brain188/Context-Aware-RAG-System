"""Metadata store: repositories, the background query-log writer, and per-query token usage.

The tables run on SQLite (aiosqlite) in a temp file, created from the ORM; the
migrations are checked against the same ORM in test_migrations.py.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from fakeredis import FakeAsyncRedis
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.db.engine import Database
from app.db.repositories import (
    FeedbackRepository,
    IndexVersionRepository,
    IngestionRunRepository,
    QueryLogRepository,
    SourceRepository,
)
from app.llm import LLMResult
from app.llm.base import log_result
from app.llm.usage import ModelUsage, UsageLedger, usage_ledger
from app.models import QueryRequest
from app.services.query_logger import (
    DatabaseQueryLog,
    FanoutQueryLog,
    JsonlQueryLog,
    QueryLogRecord,
    RetrievedRef,
)
from app.services.rag_pipeline import AnswerEvent
from conftest import FakeLLM, build_test_services, make_settings, metadata_store, sqlite_database


@pytest_asyncio.fixture
async def database(tmp_path: Path, settings: Settings) -> AsyncIterator[Database]:
    db = await metadata_store(tmp_path / "meta.db", settings)
    yield db
    await db.aclose()


def _record(request_id: str, status: str = "answered", **fields: object) -> QueryLogRecord:
    values: dict[str, object] = {
        "request_id": request_id,
        "question": f"question {request_id}",
        "status": status,
        "prompt_version": "v2",
        "model": "gen-model",
    }
    return QueryLogRecord(**{**values, **fields})


def _scored(request_id: str, status: str, top: float | None) -> QueryLogRecord:
    reranked = [] if top is None else [RetrievedRef(chunk_id="c1", score=top)]
    return _record(request_id, status, reranked=reranked)


class TestQueryLogRepository:
    @pytest.mark.asyncio
    async def test_a_record_round_trips_with_derived_columns(self, database: Database) -> None:
        record = _record(
            "req-1",
            reranked=[RetrievedRef(chunk_id="a", score=0.4), RetrievedRef(chunk_id="b", score=0.9)],
            answer="KL measures divergence [S1].",
            citations=["b"],
            latency_ms={"embed": 3.0, "total": 812.5},
            llm_usage={
                "fast": ModelUsage(calls=2, input_tokens=300, output_tokens=40),
                "gen": ModelUsage(calls=1, input_tokens=2000, output_tokens=150),
            },
        )
        repo = QueryLogRepository(database.sessions)
        await repo.add(record)
        row = await repo.get("req-1")
        assert row is not None
        assert row.top_score == 0.9
        assert (row.llm_calls, row.input_tokens, row.output_tokens) == (3, 2300, 190)
        assert row.llm_usage["gen"] == {"calls": 1, "input_tokens": 2000, "output_tokens": 150}
        assert row.total_latency_ms == 812.5
        assert row.answer == "KL measures divergence [S1]." and row.citations == ["b"]
        assert row.reranked[1] == {"chunk_id": "b", "score": 0.9}
        assert row.cost_usd is None  # priced from TASKLIST 4.8

    @pytest.mark.asyncio
    async def test_a_request_id_is_logged_once(self, database: Database) -> None:
        repo = QueryLogRepository(database.sessions)
        await repo.add(_record("req-1"))
        with pytest.raises(IntegrityError):
            await repo.add(_record("req-1"))

    @pytest.mark.asyncio
    async def test_worst_puts_thumbs_down_first_then_misses_then_low_scores(
        self, database: Database
    ) -> None:
        repo = QueryLogRepository(database.sessions)
        for record in (
            _scored("good", "answered", 0.9),
            _scored("weak", "answered", 0.2),
            _scored("unsure", "low_confidence", 0.5),
            _scored("miss", "not_covered", 0.01),
            _scored("disliked", "answered", 0.95),
            _scored("liked-miss", "not_covered", 0.001),
            _scored("cached", "answered", None),
            _scored("outage", "error", None),
            _scored("left", "cancelled", None),
        ):
            await repo.add(record)
        feedback = FeedbackRepository(database.sessions)
        await feedback.add("disliked", -1)
        await feedback.add("disliked", 1)  # any thumbs-down wins
        await feedback.add("liked-miss", 1)

        worst = await repo.worst(limit=20)

        order = [row.request_id for row, _ in worst]
        assert order == ["disliked", "miss", "unsure", "weak", "good", "cached", "liked-miss"]
        assert dict((row.request_id, rating) for row, rating in worst)["disliked"] == -1
        assert [row.request_id for row, _ in await repo.worst(limit=2)] == ["disliked", "miss"]


class TestSourceRepositories:
    @pytest.mark.asyncio
    async def test_the_content_hash_identifies_a_source(self, database: Database) -> None:
        repo = SourceRepository(database.sessions)
        first = await repo.upsert(type="book", title="PRML", uri="/books/a.pdf", content_hash="h1")
        again = await repo.upsert(
            type="book", title="Pattern Recognition", uri="/books/b.pdf", content_hash="h1"
        )
        assert again.id == first.id and again.status == "pending"
        [only] = await repo.list_all()
        assert (only.title, only.uri) == ("Pattern Recognition", "/books/b.pdf")
        assert (await repo.get_by_hash("h1")).id == first.id

    @pytest.mark.asyncio
    async def test_ingested_status_stamps_the_time(self, database: Database) -> None:
        repo = SourceRepository(database.sessions)
        source = await repo.upsert(
            type="paper", title="Attention", uri="https://x", content_hash="h"
        )
        assert source.ingested_at is None
        await repo.set_status(source.id, "ingested")
        stored = await repo.get(source.id)
        assert stored.status == "ingested" and stored.ingested_at is not None
        assert await repo.list_all(status="failed") == []
        with pytest.raises(KeyError):
            await repo.set_status("missing", "failed")

    @pytest.mark.asyncio
    async def test_runs_open_and_close(self, database: Database) -> None:
        source = await SourceRepository(database.sessions).upsert(
            type="book", title="DS", uri="/books/ds.pdf", content_hash="h"
        )
        runs = IngestionRunRepository(database.sessions)
        run = await runs.start(source.id, job_id="job-1", config={"chunk_max_tokens": 512})
        assert run.status == "running" and run.started_at is not None
        await runs.finish(
            run.id, status="succeeded", chunks_indexed=284, chunks_skipped_duplicate=2
        )
        [stored] = await runs.for_source(source.id)
        assert stored.status == "succeeded" and stored.chunks_indexed == 284
        assert stored.finished_at is not None and stored.config == {"chunk_max_tokens": 512}
        with pytest.raises(KeyError):
            await runs.finish("missing", status="failed")


class TestIndexVersionRepository:
    @staticmethod
    async def _add(repo: IndexVersionRepository, version: str) -> None:
        await repo.add(
            version=version,
            collection=f"rag_{version}",
            embedder_model="BAAI/bge-base-en-v1.5",
            embedder_dimension=768,
            chunking_config_hash="c" * 64,
            corpus_manifest_hash="m" * 64,
            schema_version=1,
        )

    @pytest.mark.asyncio
    async def test_promoting_retires_the_previous_active_build(self, database: Database) -> None:
        repo = IndexVersionRepository(database.sessions)
        await self._add(repo, "chunks_v1")
        await self._add(repo, "chunks_v2")
        assert await repo.active() is None
        await repo.promote("chunks_v1")
        await repo.promote("chunks_v2")
        assert (await repo.active()).version == "chunks_v2"
        assert (await repo.get("chunks_v1")).status == "retired"
        with pytest.raises(KeyError):
            await repo.promote("chunks_v9")


class TestFeedbackRepository:
    @pytest.mark.asyncio
    async def test_stores_verdicts_per_request(self, database: Database) -> None:
        repo = FeedbackRepository(database.sessions)
        await repo.add("req-1", -1, comment="wrong chapter", chunk_id="c1")
        await repo.add("req-1", 1)
        verdicts = await repo.for_request("req-1")
        assert [v.rating for v in verdicts] == [-1, 1]
        assert verdicts[0].comment == "wrong chapter" and verdicts[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_rejects_ratings_other_than_up_or_down(self, database: Database) -> None:
        with pytest.raises(ValueError):
            await FeedbackRepository(database.sessions).add("req-1", 0)


class _FlakyStore:
    """Fails the first save, then keeps records."""

    def __init__(self) -> None:
        self.saved: list[str] = []
        self.failures = 1

    async def add(self, record: QueryLogRecord) -> None:
        if self.failures:
            self.failures -= 1
            raise OSError("connection refused")
        self.saved.append(record.request_id)


class TestDatabaseQueryLog:
    @pytest.mark.asyncio
    async def test_saves_in_the_background(self, database: Database, settings: Settings) -> None:
        repo = QueryLogRepository(database.sessions)
        log = DatabaseQueryLog(repo, settings)
        log.write(_record("req-1"))
        await log.flush()
        assert await repo.get("req-1") is not None
        await log.aclose()

    @pytest.mark.asyncio
    async def test_a_failed_save_is_logged_and_the_writer_keeps_going(
        self, settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = _FlakyStore()
        log = DatabaseQueryLog(store, settings)
        log.write(_record("lost"))  # must not raise
        log.write(_record("kept"))
        await log.flush()
        assert store.saved == ["kept"]
        await log.aclose()

    @pytest.mark.asyncio
    async def test_drops_records_beyond_the_queue_instead_of_waiting(self, tmp_path: Path) -> None:
        store = _FlakyStore()
        store.failures = 0
        log = DatabaseQueryLog(store, make_settings(tmp_path, query_log_db_queue_size=1))
        log.write(_record("a"))
        log.write(_record("b"))  # the worker has not run yet: the queue is full
        assert log.dropped == 1
        await log.aclose()  # saves what was queued before stopping
        assert store.saved == ["a"]
        log.write(_record("c"))
        assert log.dropped == 2 and store.saved == ["a"]

    def test_write_without_an_event_loop_drops_instead_of_raising(self, settings: Settings) -> None:
        log = DatabaseQueryLog(_FlakyStore(), settings)
        log.write(_record("req-1"))
        assert log.dropped == 1

    @pytest.mark.asyncio
    async def test_fanout_isolates_a_failing_sink(self, settings: Settings) -> None:
        class Broken:
            def write(self, record: QueryLogRecord) -> None:
                raise RuntimeError("bug")

            async def aclose(self) -> None:
                pass

        jsonl = JsonlQueryLog(settings)
        fanout = FanoutQueryLog(Broken(), jsonl)
        fanout.write(_record("req-1"))
        await fanout.aclose()
        [line] = settings.query_log_path.read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["request_id"] == "req-1"


class TestUsageLedger:
    def test_sums_calls_per_model_for_open_requests_only(self) -> None:
        ledger = UsageLedger()
        ledger.add("req-1", "gen", 10, 5)  # not open yet: ignored
        ledger.open("req-1")
        ledger.add("req-1", "fast", 100, 10)
        ledger.add("req-1", "fast", 50, None)  # provider reported no output tokens
        ledger.add("req-2", "fast", 1, 1)
        usage = ledger.close("req-1")
        assert usage == {"fast": ModelUsage(calls=2, input_tokens=150, output_tokens=10)}
        assert ledger.close("req-1") == {}

    def test_every_provider_call_reports_through_log_result(self) -> None:
        usage_ledger.open("req-x")
        log_result("generate", LLMResult("ok", "m", 7, 3, 1.0, "stop"), "req-x")
        assert usage_ledger.close("req-x") == {
            "m": ModelUsage(calls=1, input_tokens=7, output_tokens=3)
        }


async def _answer(services, question: str, request_id: str) -> str:
    query = services.pipeline.prepare(QueryRequest(question=question), request_id)
    status = ""
    async for event in services.pipeline.run(query):
        if isinstance(event, AnswerEvent):
            status = event.answer.status
    return status


def _count_grader_tokens(llm: FakeLLM) -> None:
    """Make the fake grader report usage the way the provider clients do."""
    grade = llm.generate_structured

    async def counted(**kwargs: object):
        result = LLMResult("{}", "fast-model", 120, 15, 1.0, "stop")
        log_result("structured", result, str(kwargs["request_id"]))
        return await grade(**kwargs)

    llm.generate_structured = counted


class TestPipelineWritesQueryRows:
    @pytest.mark.asyncio
    async def test_every_query_writes_a_row_with_answer_and_tokens(
        self, tmp_path: Path, settings: Settings, llm: FakeLLM, redis: FakeAsyncRedis
    ) -> None:
        database = await metadata_store(tmp_path / "meta.db", settings)
        repo = QueryLogRepository(database.sessions)
        db_log = DatabaseQueryLog(repo, settings)
        services = await build_test_services(
            settings, llm, redis, query_log=FanoutQueryLog(JsonlQueryLog(settings), db_log)
        )
        _count_grader_tokens(llm)

        assert await _answer(services, "What is the KL divergence?", "req-kl") == "answered"
        assert await _answer(services, "Tell me about quantum gravity", "req-qg") == "not_covered"
        await db_log.flush()

        kl, qg = await repo.get("req-kl"), await repo.get("req-qg")
        assert kl.status == "answered" and kl.answer.startswith("The KL divergence")
        assert kl.top_score == pytest.approx(0.95) and kl.grade == "correct"
        assert (kl.llm_calls, kl.input_tokens, kl.output_tokens) == (1, 120, 15)
        assert kl.llm_usage == {
            "fast-model": {"calls": 1, "input_tokens": 120, "output_tokens": 15}
        }
        assert kl.total_latency_ms is not None and kl.session_hash is not None
        assert kl.index_collection == settings.qdrant_collection  # the build that answered
        assert qg.status == "not_covered" and qg.llm_calls == 0  # rerank floor: no LLM call
        records = [json.loads(line) for line in settings.query_log_path.read_text().splitlines()]
        assert records[0]["llm_usage"]["fast-model"]["calls"] == 1  # JSONL has it too
        await services.query_log.aclose()
        await database.aclose()

    @pytest.mark.asyncio
    async def test_a_broken_database_never_fails_the_answer(
        self, tmp_path: Path, settings: Settings, llm: FakeLLM, redis: FakeAsyncRedis
    ) -> None:
        database = sqlite_database(tmp_path / "unmigrated.db", settings)  # no tables
        db_log = DatabaseQueryLog(QueryLogRepository(database.sessions), settings)
        services = await build_test_services(
            settings, llm, redis, query_log=FanoutQueryLog(JsonlQueryLog(settings), db_log)
        )

        assert await _answer(services, "What is the KL divergence?", "req-1") == "answered"
        await db_log.flush()  # the save failed and was logged

        [line] = settings.query_log_path.read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["status"] == "answered"
        await services.query_log.aclose()
        await database.aclose()


@pytest.mark.asyncio
async def test_pending_rows_are_saved_on_shutdown(database: Database, settings: Settings) -> None:
    repo = QueryLogRepository(database.sessions)
    log = DatabaseQueryLog(repo, settings)
    for i in range(5):
        log.write(_record(f"req-{i}"))
    await log.aclose()
    saved = await asyncio.gather(*(repo.get(f"req-{i}") for i in range(5)))
    assert all(row is not None for row in saved)
