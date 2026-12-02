"""Feedback capture (TASKLIST 1.7): POST /api/feedback, stored next to its query log row.

The metadata store runs on SQLite. The end-to-end test asks a question through
the API (its row is written by the background query-log writer), sends feedback
on the answer, and reads the verdict back joined to the query.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.engine import Database
from app.db.repositories import FeedbackRepository, QueryLogRepository
from app.errors import FeedbackRejectedError, FeedbackUnavailableError, NotFoundError
from app.main import create_app
from app.models import FeedbackRequest
from app.services.feedback import FeedbackService
from app.services.query_logger import DatabaseQueryLog, FanoutQueryLog, JsonlQueryLog
from app.services.query_logger import QueryLogRecord
from conftest import CHUNK_IDS, FakeLLM, build_test_services, metadata_store, sqlite_database
from evaluation.feedback_report import main as report_main
from evaluation.feedback_report import table_line, training_example

CITED = "1b4e28ba-2fa1-4d3b-a3f5-ef19b5a7633b"
OTHER = "6fa459ea-ee8a-4ca4-894e-db77e160355e"


def _migrated(path: Path, settings: Settings) -> Database:
    """A fresh Database on a SQLite file whose tables exist (created on another loop)."""

    async def create() -> None:
        await (await metadata_store(path, settings)).aclose()

    asyncio.run(create())
    return sqlite_database(path, settings)


def _record(request_id: str, citations: list[str] | None = None) -> QueryLogRecord:
    return QueryLogRecord(
        request_id=request_id,
        question=f"question {request_id}",
        status="answered",
        answer="An answer [S1].",
        citations=citations if citations is not None else [CITED],
        prompt_version="v2",
        model="gen-model",
    )


class FakeClock:
    """A clock that advances only when the service sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _service(database: Database | None, settings: Settings, clock: FakeClock) -> FeedbackService:
    return FeedbackService(database, settings, sleep=clock.sleep, clock=clock)


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------


class TestFeedbackService:
    @pytest.mark.asyncio
    async def test_stores_a_verdict_on_a_logged_answer(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        await QueryLogRepository(database.sessions).add(_record("q1"))
        receipt = await _service(database, settings, FakeClock()).submit(
            FeedbackRequest(
                request_id="q1", rating="down", comment="  wrong page  ", chunk_id=CITED
            ),
            "fb-req",
        )
        assert (receipt.rating, receipt.comment, receipt.chunk_id) == ("down", "wrong page", CITED)
        [row] = await FeedbackRepository(database.sessions).for_request("q1")
        assert (row.rating, row.comment, row.chunk_id) == (-1, "wrong page", CITED)
        assert receipt.feedback_id == row.id
        await database.aclose()

    @pytest.mark.asyncio
    async def test_a_blank_comment_is_stored_as_none(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        await QueryLogRepository(database.sessions).add(_record("q1"))
        receipt = await _service(database, settings, FakeClock()).submit(
            FeedbackRequest(request_id="q1", rating="up", comment="   "), "fb"
        )
        assert receipt.comment is None and receipt.chunk_id is None
        await database.aclose()

    @pytest.mark.asyncio
    async def test_waits_for_a_query_row_still_being_written(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        clock = FakeClock()
        repo = QueryLogRepository(database.sessions)

        async def sleep_then_write(seconds: float) -> None:
            await clock.sleep(seconds)
            if len(clock.sleeps) == 2:  # the background writer lands after two polls
                await repo.add(_record("late"))

        service = FeedbackService(database, settings, sleep=sleep_then_write, clock=clock)
        receipt = await service.submit(FeedbackRequest(request_id="late", rating="up"), "fb")
        assert receipt.request_id == "late" and len(clock.sleeps) == 2
        await database.aclose()

    @pytest.mark.asyncio
    async def test_an_unknown_request_id_is_refused_after_the_wait(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        clock = FakeClock()
        with pytest.raises(NotFoundError, match="nope"):
            await _service(database, settings, clock).submit(
                FeedbackRequest(request_id="nope", rating="up"), "fb"
            )
        assert sum(clock.sleeps) == pytest.approx(settings.feedback_query_wait_seconds)
        assert await FeedbackRepository(database.sessions).for_request("nope") == []
        await database.aclose()

    @pytest.mark.asyncio
    async def test_a_chunk_the_answer_did_not_cite_is_refused(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        await QueryLogRepository(database.sessions).add(_record("q1"))
        with pytest.raises(FeedbackRejectedError, match="not cited"):
            await _service(database, settings, FakeClock()).submit(
                FeedbackRequest(request_id="q1", rating="down", chunk_id=OTHER), "fb"
            )
        assert await FeedbackRepository(database.sessions).for_request("q1") == []
        await database.aclose()

    @pytest.mark.asyncio
    async def test_without_a_database_feedback_is_unavailable(self, settings: Settings) -> None:
        with pytest.raises(FeedbackUnavailableError, match="DATABASE_URL"):
            await _service(None, settings, FakeClock()).submit(
                FeedbackRequest(request_id="q1", rating="up"), "fb"
            )

    @pytest.mark.asyncio
    async def test_a_failing_database_is_unavailable(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = sqlite_database(tmp_path / "unmigrated.db", settings)  # no tables
        with pytest.raises(FeedbackUnavailableError, match="not saved"):
            await _service(database, settings, FakeClock()).submit(
                FeedbackRequest(request_id="q1", rating="up"), "fb"
            )
        await database.aclose()


class TestFeedbackJoin:
    @pytest.mark.asyncio
    async def test_feedback_comes_back_joined_to_its_query(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        await QueryLogRepository(database.sessions).add(_record("q1"))
        feedback = FeedbackRepository(database.sessions)
        await feedback.add("q1", 1)
        await feedback.add("q1", -1, "changed my mind", CITED)
        await feedback.add("ghost", -1)  # its query row was never written

        rows = await feedback.with_queries()
        assert [(f.request_id, f.rating, q.question if q else None) for f, q in rows] == [
            ("ghost", -1, None),
            ("q1", -1, "question q1"),
            ("q1", 1, "question q1"),
        ]
        downs = await feedback.with_queries(rating=-1)
        assert [f.request_id for f, _ in downs] == ["ghost", "q1"]
        later = datetime.now(timezone.utc) + timedelta(days=1)
        assert await feedback.with_queries(since=later) == []
        assert len(await feedback.with_queries(limit=1)) == 1
        await database.aclose()


# ---------------------------------------------------------------------------
# The API, end to end
# ---------------------------------------------------------------------------


def _client_with_database(
    settings: Settings, llm: FakeLLM, database: Database | None
) -> TestClient:
    redis = FakeAsyncRedis(server=FakeServer())
    query_log = JsonlQueryLog(settings)
    if database is not None:
        db_log = DatabaseQueryLog(QueryLogRepository(database.sessions), settings)
        query_log = FanoutQueryLog(query_log, db_log)
    services = asyncio.run(build_test_services(settings, llm, redis, query_log=query_log))
    services.database = database
    return TestClient(create_app(settings=settings, services=services))


class TestFeedbackApi:
    def test_feedback_on_an_answer_is_joined_to_its_query_log(
        self, tmp_path: Path, settings: Settings, llm: FakeLLM
    ) -> None:
        path = tmp_path / "meta.db"
        with _client_with_database(settings, llm, _migrated(path, settings)) as client:
            answer = client.post(
                "/api/query/sync", json={"question": "What is the KL divergence?"}
            ).json()["answer"]
            cited = answer["citations"][0]["chunk_id"]
            assert cited == CHUNK_IDS["kl"]
            # Sent at once: the query row may still be on the background writer's queue.
            response = client.post(
                "/api/feedback",
                json={
                    "request_id": answer["request_id"],
                    "rating": "up",
                    "comment": "clear and cited",
                    "chunk_id": cited,
                },
            )
            assert response.status_code == 201, response.text
            receipt = response.json()
            assert receipt["request_id"] == answer["request_id"] and receipt["chunk_id"] == cited

        async def joined() -> list:
            database = sqlite_database(path, settings)
            rows = await FeedbackRepository(database.sessions).with_queries()
            await database.aclose()
            return rows

        [(feedback, query)] = asyncio.run(joined())
        assert query is not None and query.question == "What is the KL divergence?"
        assert (feedback.rating, feedback.chunk_id) == (1, cited)
        assert cited in query.citations and query.status == "answered"
        example = training_example(feedback, query)
        assert example["query"]["question"] == "What is the KL divergence?"
        assert example["clicked_chunk_id"] == cited and example["rating"] == 1

    def test_errors(self, tmp_path: Path, settings: Settings, llm: FakeLLM) -> None:
        quick = settings.model_copy(update={"feedback_query_wait_seconds": 0.0})
        database = _migrated(tmp_path / "meta.db", quick)
        with _client_with_database(quick, llm, database) as client:
            unknown = client.post("/api/feedback", json={"request_id": "nope", "rating": "up"})
            assert unknown.status_code == 404 and unknown.json()["error"] == "not_found"
            bad = client.post("/api/feedback", json={"request_id": "q1", "rating": "meh"})
            assert bad.status_code == 422 and bad.json()["error"] == "validation_error"
            spaced = client.post("/api/feedback", json={"request_id": "a b", "rating": "up"})
            assert spaced.status_code == 422
            not_uuid = client.post(
                "/api/feedback", json={"request_id": "q1", "rating": "up", "chunk_id": "x"}
            )
            assert not_uuid.status_code == 422

    def test_a_chunk_not_cited_is_422(
        self, tmp_path: Path, settings: Settings, llm: FakeLLM
    ) -> None:
        with _client_with_database(settings, llm, _migrated(tmp_path / "m.db", settings)) as c:
            answer = c.post("/api/query/sync", json={"question": "What is the KL divergence?"})
            rid = answer.json()["answer"]["request_id"]
            response = c.post(
                "/api/feedback", json={"request_id": rid, "rating": "down", "chunk_id": OTHER}
            )
            assert response.status_code == 422 and response.json()["error"] == "invalid_feedback"

    def test_without_a_database_it_is_503(self, settings: Settings, llm: FakeLLM) -> None:
        with _client_with_database(settings, llm, None) as client:
            response = client.post("/api/feedback", json={"request_id": "q1", "rating": "up"})
            assert response.status_code == 503
            assert response.json()["error"] == "feedback_unavailable"


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


class TestFeedbackReport:
    @pytest.mark.asyncio
    async def test_lines_and_examples(self, tmp_path: Path, settings: Settings) -> None:
        database = await metadata_store(tmp_path / "m.db", settings)
        await QueryLogRepository(database.sessions).add(_record("q1"))
        feedback = FeedbackRepository(database.sessions)
        await feedback.add("q1", -1, "wrong\nsection", CITED)
        await feedback.add("ghost", 1)
        (ghost, none), (down, query) = await feedback.with_queries()
        await database.aclose()

        line = table_line(down, query)
        assert "down" in line and "question q1" in line and "cite" in line
        assert "comment: wrong section" in line
        assert "(not logged)" in table_line(ghost, none)
        assert training_example(ghost, none)["query"] is None
        assert training_example(down, query)["query"]["citations"] == [CITED]

    def test_needs_a_database(
        self, monkeypatch: pytest.MonkeyPatch, settings: Settings, capsys
    ) -> None:
        monkeypatch.setattr("evaluation.feedback_report.get_settings", lambda: settings)
        assert report_main([]) == 1
        assert "DATABASE_URL" in capsys.readouterr().out

    def test_exports_jsonl(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: Settings, capsys
    ) -> None:
        path = tmp_path / "m.db"
        with_db = settings.model_copy(
            update={"database_url": f"sqlite+aiosqlite:///{path.as_posix()}"}
        )
        database = _migrated(path, with_db)

        async def seed() -> None:
            await QueryLogRepository(database.sessions).add(_record("q1"))
            await FeedbackRepository(database.sessions).add("q1", 1)
            await database.aclose()

        asyncio.run(seed())
        monkeypatch.setattr("evaluation.feedback_report.get_settings", lambda: with_db)
        out = tmp_path / "fb.jsonl"
        assert report_main(["--rating", "up", "--jsonl", str(out)]) == 0
        assert "question q1" in capsys.readouterr().out
        [line] = out.read_text(encoding="utf-8").splitlines()
        assert '"question": "question q1"' in line
