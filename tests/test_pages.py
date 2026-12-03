"""Page images (GET /api/pages), private mode, and /api/info (TASKLIST 1.8, API side).

PDFs are made with PyMuPDF in a temp folder; the build record that maps a
source_id to its file lives in local Qdrant's collection metadata, as the
index registry writes it.
"""

import asyncio
import hashlib
import uuid
from pathlib import Path

import fitz
import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.dependencies import private_settings
from app.errors import NotFoundError, PrivateModeUnavailableError
from app.main import create_app
from app.models import Chunk, ChunkMetadata, Citation, ScoredChunk
from app.retrieval.sparse_encoder import BM25SparseEncoder
from app.services.citation import finalize_citations
from app.services.library import LibraryCatalog
from app.services.page_renderer import PageRenderer, highlight_lines, source_id_of
from conftest import FakeLLM, build_test_services, make_settings
from pipeline.vector_store import build_points, collection_schema

PNG = b"\x89PNG"
CHUNK_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, "attention-chunk"))
TEXT = "Scaled dot-product attention divides by the square root of the key size."


def _pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 100), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path, page_cache_dir=tmp_path / "page_cache")


async def _qdrant(
    settings: Settings, books: list[dict], chunks: list[Chunk] = ()
) -> AsyncQdrantClient:
    client = AsyncQdrantClient(location=":memory:")
    dense, sparse = collection_schema(settings)
    await client.create_collection(
        settings.qdrant_collection, vectors_config=dense, sparse_vectors_config=sparse
    )
    await client.update_collection(settings.qdrant_collection, metadata={"books": books})
    if chunks:
        points = build_points(list(chunks), BM25SparseEncoder(settings), settings)
        await client.upsert(settings.qdrant_collection, points=points)
    return client


def _chunk(source_id: str, page: int = 1) -> Chunk:
    meta = ChunkMetadata(
        book="Attention",
        chapter="3 Model",
        section="3.2.1 Scaled Dot-Product Attention",
        page_start=page,
        page_end=page,
        source_path="/papers/x.pdf",
        content_hash="h",
        source_id=source_id,
        source_type="paper",
        arxiv_id="1706.03762",
    )
    return Chunk(chunk_id=CHUNK_ID, text=TEXT, metadata=meta, embedding=[1.0, 0.0, 0.0, 0.0])


def _renderer(client: AsyncQdrantClient, settings: Settings) -> PageRenderer:
    return PageRenderer(client, LibraryCatalog(client, settings), settings)


class TestSourceIds:
    def test_v2_entries_carry_theirs_and_v1_books_derive_one(self) -> None:
        assert source_id_of({"source_id": "arxiv:1706.03762v7"}) == "arxiv:1706.03762v7"
        assert source_id_of({"sha256": "ab" * 32}) == "book:" + "ab" * 8
        assert source_id_of({"sha256": "ab" * 32, "type": "paper"}) is None
        assert source_id_of({"title": "no hash"}) is None

    def test_highlight_lines_skip_short_ones(self) -> None:
        text = "3.2.1\n  Scaled   dot-product attention\ndiscriminant analysis\nx"
        assert highlight_lines(text) == ["Scaled dot-product attention"]

    def test_citations_carry_the_source_id(self) -> None:
        chunks = [ScoredChunk(chunk=_chunk("arxiv:1706.03762v7"), score=1.0)]
        _, [citation] = finalize_citations("It divides by root d [S1].", chunks)
        assert isinstance(citation, Citation) and citation.source_id == "arxiv:1706.03762v7"


class TestPageRenderer:
    def test_renders_a_page_and_caches_it(self, tmp_path: Path, settings: Settings) -> None:
        pdf = _pdf(tmp_path / "book.pdf", ["first page", "second page"])
        book = {"title": "Book", "source_path": str(pdf), "sha256": _sha(pdf)}

        async def run() -> None:
            renderer = _renderer(await _qdrant(settings, [book]), settings)
            source_id = f"book:{_sha(pdf)[:16]}"
            png = await renderer.render(source_id, 2, 72)
            assert png.startswith(PNG)
            cached = list(settings.page_cache_dir.rglob("*.png"))
            assert len(cached) == 1 and cached[0].read_bytes() == png
            pdf.unlink()  # a cached page no longer needs the file
            assert await renderer.render(source_id, 2, 72) == png

        asyncio.run(run())

    def test_unknown_sources_and_pages_are_404(self, tmp_path: Path, settings: Settings) -> None:
        pdf = _pdf(tmp_path / "book.pdf", ["only page"])
        book = {
            "title": "Book",
            "source_path": str(pdf),
            "sha256": _sha(pdf),
            "source_id": "book:x",
        }

        async def run() -> None:
            renderer = _renderer(await _qdrant(settings, [book]), settings)
            with pytest.raises(NotFoundError, match="No indexed document"):
                await renderer.render("book:nope", 1, 72)
            with pytest.raises(NotFoundError, match="not in this document"):
                await renderer.render("book:x", 5, 72)

        asyncio.run(run())

    def test_a_changed_or_missing_file_is_not_shown(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        pdf = _pdf(tmp_path / "book.pdf", ["original"])
        entries = [
            {"title": "Edited", "source_path": str(pdf), "sha256": "0" * 64, "source_id": "book:e"},
            {"title": "Gone", "source_path": str(tmp_path / "gone.pdf"), "source_id": "book:g"},
        ]

        async def run() -> None:
            renderer = _renderer(await _qdrant(settings, entries), settings)
            with pytest.raises(NotFoundError, match="changed since it was indexed"):
                await renderer.render("book:e", 1, 72)
            with pytest.raises(NotFoundError, match="not on this machine"):
                await renderer.render("book:g", 1, 72)

        asyncio.run(run())

    def test_highlights_the_cited_chunk(self, tmp_path: Path, settings: Settings) -> None:
        pdf = _pdf(tmp_path / "paper.pdf", [TEXT])
        source_id = "arxiv:1706.03762v7"
        paper = {
            "title": "Attention",
            "source_path": str(pdf),
            "sha256": _sha(pdf),
            "source_id": source_id,
            "type": "paper",
        }

        async def run() -> None:
            client = await _qdrant(settings, [paper], [_chunk(source_id)])
            renderer = _renderer(client, settings)
            plain = await renderer.render(source_id, 1, 72)
            marked = await renderer.render(source_id, 1, 72, chunk_id=CHUNK_ID)
            assert marked.startswith(PNG) and marked != plain
            # A chunk of another document is not highlighted.
            other = await renderer.render(source_id, 1, 72, chunk_id=str(uuid.uuid4()))
            assert other == plain

        asyncio.run(run())

    def test_a_v1_chunk_finds_its_page_through_its_file(
        self, tmp_path: Path, settings: Settings
    ) -> None:
        pdf = _pdf(tmp_path / "book.pdf", [TEXT])
        legacy = {"title": "Book", "source_path": str(pdf), "sha256": _sha(pdf)}  # no source_id
        chunk = _chunk("unused")
        chunk.metadata.source_id = None  # indexed before contract v2
        chunk.metadata.source_type = "book"
        chunk.metadata.source_path = str(pdf)
        stranger = _chunk("unused").model_copy(update={"chunk_id": str(uuid.uuid4())})
        stranger.metadata.source_id = None
        stranger.metadata.source_path = str(tmp_path / "not-indexed.pdf")

        async def run() -> None:
            client = await _qdrant(settings, [legacy], [chunk, stranger])
            renderer = _renderer(client, settings)
            marked = await renderer.render(None, 1, 72, chunk_id=CHUNK_ID)
            plain = await renderer.render(f"book:{_sha(pdf)[:16]}", 1, 72)
            assert marked.startswith(PNG) and marked != plain  # highlighted
            with pytest.raises(NotFoundError, match="not in the index record"):
                await renderer.render(None, 1, 72, chunk_id=stranger.chunk_id)
            with pytest.raises(NotFoundError):
                await renderer.render(None, 1, 72, chunk_id=str(uuid.uuid4()))

        asyncio.run(run())

    def test_the_cache_stays_under_its_limit(self, tmp_path: Path, settings: Settings) -> None:
        small = settings.model_copy(update={"page_cache_max_mb": 0})
        pdf = _pdf(tmp_path / "book.pdf", ["a", "b", "c"])
        book = {"title": "B", "source_path": str(pdf), "sha256": _sha(pdf), "source_id": "book:b"}

        async def run() -> None:
            renderer = _renderer(await _qdrant(small, [book]), small)
            for page in (1, 2, 3):
                await renderer.render("book:b", page, 72)
            assert list(small.page_cache_dir.rglob("*.png")) == []

        asyncio.run(run())


def _client(settings: Settings, llm: FakeLLM, books: list[dict] | None = None) -> TestClient:
    services = asyncio.run(build_test_services(settings, llm, FakeAsyncRedis(server=FakeServer())))
    if books is not None:
        asyncio.run(
            services.qdrant.update_collection(settings.qdrant_collection, metadata={"books": books})
        )
    return TestClient(create_app(settings=settings, services=services))


class TestPagesRoute:
    def test_serves_an_immutable_png(
        self, tmp_path: Path, settings: Settings, llm: FakeLLM
    ) -> None:
        pdf = _pdf(tmp_path / "book.pdf", ["page one"])
        book = {"title": "B", "source_path": str(pdf), "sha256": _sha(pdf), "source_id": "book:b"}
        with _client(settings, llm, [book]) as client:
            response = client.get("/api/pages", params={"source_id": "book:b", "page": 1})
            assert response.status_code == 200
            assert response.headers["content-type"] == "image/png"
            assert "immutable" in response.headers["cache-control"]
            assert response.content.startswith(PNG)
            missing = client.get("/api/pages", params={"source_id": "book:b", "page": 9})
            assert missing.status_code == 404

    @pytest.mark.parametrize(
        "params",
        [
            {"source_id": "../../etc/passwd", "page": 1},
            {"source_id": "C:/books/a.pdf", "page": 1},
            {"source_id": "book:b", "page": 0},
            {"source_id": "book:b", "page": 1, "dpi": 1000},
            {"source_id": "book:b", "page": 1, "chunk_id": "not-a-uuid"},
            {"page": 1},  # neither a source nor a chunk
        ],
    )
    def test_refuses_paths_and_bad_values(
        self, settings: Settings, llm: FakeLLM, params: dict
    ) -> None:
        with _client(settings, llm, []) as client:
            assert client.get("/api/pages", params=params).status_code == 422


class TestPrivateMode:
    def test_settings_send_every_call_to_ollama(self, settings: Settings) -> None:
        assert private_settings(settings) is None
        private = private_settings(
            settings.model_copy(
                update={"ollama_generation_model": "qwen3:8b", "llm_fallback_provider": "groq"}
            )
        )
        assert (private.llm_provider, private.llm_generation_model, private.llm_fast_model) == (
            "ollama",
            "qwen3:8b",
            "qwen3:8b",
        )
        assert private.llm_fallback_provider is None  # never falls back to a cloud LLM

    def test_off_by_default(self, settings: Settings, llm: FakeLLM) -> None:
        with _client(settings, llm) as client:
            assert client.get("/api/info").json() == {
                "model": f"{settings.llm_provider}:{settings.llm_generation_model}",
                "private_model": None,
                "page_images": True,
            }
            response = client.post(
                "/api/query/sync", json={"question": "What is the KL divergence?", "private": True}
            )
            assert response.status_code == 400
            assert response.json()["error"] == "private_mode_unavailable"

    def test_a_private_query_runs_on_the_private_pipeline(
        self, settings: Settings, llm: FakeLLM
    ) -> None:
        local = FakeLLM()
        local.model = "local-model"
        local.answer = "Locally: the KL divergence compares distributions [S1]."
        redis = FakeAsyncRedis(server=FakeServer())
        services = asyncio.run(build_test_services(settings, llm, redis))
        private = asyncio.run(build_test_services(settings, local, redis))
        services.private_pipeline = private.pipeline
        with TestClient(create_app(settings=settings, services=services)) as client:
            assert client.get("/api/info").json()["private_model"] == "ollama:local-model"
            body = {"question": "What is the KL divergence?", "private": True}
            answer = client.post("/api/query/sync", json=body).json()["answer"]
            assert answer["text"].startswith("Locally")
            assert "answer" in local.calls and "answer" not in llm.calls
        asyncio.run(private.query_log.aclose())

    def test_pipeline_for(self, settings: Settings, llm: FakeLLM) -> None:
        services = asyncio.run(
            build_test_services(settings, llm, FakeAsyncRedis(server=FakeServer()))
        )
        assert services.pipeline_for(False) is services.pipeline
        with pytest.raises(PrivateModeUnavailableError):
            services.pipeline_for(True)
