"""Index versioning: builds behind an alias, promotion, rollback, adoption, the Postgres mirror.

Qdrant runs in local in-memory mode, which supports aliases. A fake ingest
writes a couple of points per book the way pipeline.ingest does (through the
real vector_store functions and record_book), so no PDF or model is needed.
"""

import asyncio
import uuid
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
)

from app.config import Settings, get_settings
from app.db.repositories import IndexVersionRepository
from app.models import Chunk, ChunkMetadata
from app.services.index_version import IndexVersionProvider, embedder_stamp, sparse_stamp
from conftest import make_settings, metadata_store
from pipeline.index_registry import (
    PROMOTED_FROM_KEY,
    BookSource,
    RegistryError,
    adopt,
    alias_target,
    apply_overrides,
    build,
    corpus_of,
    drop,
    get_build,
    list_builds,
    promote,
    record_book,
    rollback,
    write_target,
)
from pipeline.vector_store import (
    CollectionSchemaError,
    collection_schema,
    ensure_collection,
    upsert_chunks,
)

ALIAS = "chunks_active"


def _books(tmp_path: Path, *titles: str) -> list[BookSource]:
    books = []
    for title in titles:
        path = tmp_path / f"{title}.pdf"
        path.write_bytes(f"%PDF {title}".encode())
        books.append(BookSource(title, str(path)))
    return books


def _chunks(title: str, source_path: str, collection: str, count: int) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{title}/{i}")),
            text=f"{title} part {i}",
            embedding=[1.0, 0.0, 0.0, 0.0],
            metadata=ChunkMetadata(
                book=title,
                chapter="1 Intro",
                section="1 Intro",
                page_start=i + 1,
                page_end=i + 1,
                source_path=source_path,
                content_hash=f"{title}-{i}",
            ),
        )
        for i in range(count)
    ]


class FakeIngest:
    """Writes *per_book* points per book into the named build; fails the titles in *fail*."""

    def __init__(self, client: QdrantClient, settings: Settings, per_book: int = 2) -> None:
        self.client, self.settings, self.per_book = client, settings, per_book
        self.fail: set[str] = set()
        self.calls: list[tuple[str, str]] = []

    def __call__(self, pdf_path: str | Path, book_title: str, *, collection: str) -> dict:
        self.calls.append((book_title, collection))
        if book_title in self.fail:
            return {"status": "error", "detail": "extraction failed"}
        target = self.settings.model_copy(update={"qdrant_collection": collection})
        ensure_collection(self.client, target)
        chunks = _chunks(book_title, str(pdf_path), collection, self.per_book)
        upsert_chunks(self.client, chunks, target)
        book = {"title": book_title, "source_path": str(pdf_path), "sha256": "x", "chunks": 2}
        record_book(self.client, collection, book)
        return {"status": "ok"}


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(location=":memory:")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def _first_build(client: QdrantClient, settings: Settings, tmp_path: Path) -> list[BookSource]:
    """chunks_v1 with two books, serving queries through the alias."""
    books = _books(tmp_path, "PRML", "ESL")
    ingest = FakeIngest(client, settings)
    for book in books:
        ingest(book.source_path, book.title, collection=write_target(client, settings))
    return books


class TestWriteTarget:
    def test_a_fresh_install_gets_a_first_build_behind_the_alias(
        self, client: QdrantClient, settings: Settings
    ) -> None:
        assert write_target(client, settings) == "chunks_v1"
        assert alias_target(client, ALIAS) == "chunks_v1"
        assert get_build(client, settings, "chunks_v1").status == "active"
        assert write_target(client, settings) == "chunks_v1"  # stable afterwards

    def test_an_unversioned_collection_is_written_in_place(
        self, client: QdrantClient, tmp_path: Path
    ) -> None:
        legacy = make_settings(tmp_path, qdrant_collection="rag_chunks")
        ensure_collection(client, legacy)
        assert write_target(client, legacy) == "rag_chunks"
        assert alias_target(client, "rag_chunks") is None

    def test_ingest_into_a_build_cut_another_way_is_refused(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        _first_build(client, settings, tmp_path)
        other = make_settings(tmp_path, chunk_max_tokens=384, qdrant_collection="chunks_v1")
        with pytest.raises(CollectionSchemaError, match="index_registry build"):
            ensure_collection(client, other)


class TestBuild:
    def test_a_rebuild_fills_a_new_collection_while_the_old_one_serves(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        _first_build(client, settings, tmp_path)
        smaller = make_settings(tmp_path, chunk_max_tokens=384)
        ingest = FakeIngest(client, smaller)

        result = build(client, smaller, corpus_of(client, "chunks_v1"), ingest)

        assert result.name == "chunks_v2" and result.status == "ready" and result.points == 4
        assert {t for t, _ in ingest.calls} == {"PRML", "ESL"}
        assert alias_target(client, ALIAS) == "chunks_v1"  # nothing moved
        v1, v2 = get_build(client, settings, "chunks_v1"), result
        assert v2.metadata["chunk_max_tokens"] == 384
        assert v2.metadata["chunking_config_hash"] != v1.metadata["chunking_config_hash"]
        assert v2.metadata["corpus_manifest_hash"] == v1.metadata["corpus_manifest_hash"]
        assert [b.name for b in list_builds(client, settings)] == ["chunks_v1", "chunks_v2"]

    def test_a_failed_book_marks_the_build_failed_and_unpromotable(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        books = _first_build(client, settings, tmp_path)
        ingest = FakeIngest(client, settings)
        ingest.fail = {"ESL"}
        with pytest.raises(RegistryError, match="'ESL' failed"):
            build(client, settings, books, ingest)
        assert get_build(client, settings, "chunks_v2").status == "failed"
        with pytest.raises(RegistryError, match="status is 'failed'"):
            promote(client, settings, "chunks_v2")

    def test_missing_files_stop_the_build_before_it_starts(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        with pytest.raises(RegistryError, match="not found"):
            build(client, settings, [BookSource("Gone", str(tmp_path / "gone.pdf"))], None)
        assert not client.get_collections().collections


class TestPromotion:
    def _two_builds(self, client: QdrantClient, settings: Settings, tmp_path: Path) -> None:
        books = _first_build(client, settings, tmp_path)
        build(client, settings, books, FakeIngest(client, settings, per_book=3))

    def test_promote_moves_the_alias_and_rollback_moves_it_back(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        self._two_builds(client, settings, tmp_path)
        assert client.count(ALIAS).count == 4

        assert promote(client, settings, "chunks_v2") == "chunks_v1"
        assert alias_target(client, ALIAS) == "chunks_v2"
        assert client.count(ALIAS).count == 6  # queries through the alias see the new build
        assert get_build(client, settings, "chunks_v1").status == "retired"
        assert get_build(client, settings, "chunks_v2").metadata[PROMOTED_FROM_KEY] == "chunks_v1"

        assert rollback(client, settings) == "chunks_v1"
        assert alias_target(client, ALIAS) == "chunks_v1" and client.count(ALIAS).count == 4
        assert get_build(client, settings, "chunks_v2").status == "retired"

    def test_a_build_missing_a_served_book_needs_force(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        books = _first_build(client, settings, tmp_path)
        build(client, settings, books[:1], FakeIngest(client, settings))
        with pytest.raises(RegistryError, match="lacks: ESL"):
            promote(client, settings, "chunks_v2")
        promote(client, settings, "chunks_v2", force=True)
        assert alias_target(client, ALIAS) == "chunks_v2"

    def test_a_build_from_another_embedder_is_refused(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        self._two_builds(client, settings, tmp_path)
        other = make_settings(tmp_path, embedding_model="BAAI/bge-large-en-v1.5")
        with pytest.raises(RegistryError, match="the app would refuse it"):
            promote(client, other, "chunks_v2")

    def test_the_alias_name_must_not_be_a_collection(
        self, client: QdrantClient, tmp_path: Path
    ) -> None:
        legacy = make_settings(tmp_path, qdrant_collection="rag_chunks")
        ensure_collection(client, legacy)
        with pytest.raises(RegistryError, match="not an alias"):
            promote(client, legacy, "rag_chunks")

    def test_drop_keeps_the_serving_build_and_the_rollback_target(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        self._two_builds(client, settings, tmp_path)
        promote(client, settings, "chunks_v2")
        with pytest.raises(RegistryError, match="serves queries"):
            drop(client, settings, "chunks_v2")
        with pytest.raises(RegistryError, match="rollback target"):
            drop(client, settings, "chunks_v1")
        drop(client, settings, "chunks_v1", force=True)
        assert [b.name for b in list_builds(client, settings)] == ["chunks_v2"]
        with pytest.raises(RegistryError, match="records no earlier build"):
            rollback(client, settings)


class TestAdopt:
    def test_an_existing_collection_goes_behind_the_alias_without_a_copy(
        self, client: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        legacy = make_settings(tmp_path, qdrant_collection="rag_chunks")
        # Like the live index: ingested before chunking (and the build record) were stamped.
        dense, sparse = collection_schema(legacy)
        client.create_collection(
            "rag_chunks",
            vectors_config=dense,
            sparse_vectors_config=sparse,
            metadata={**embedder_stamp(legacy), **sparse_stamp(legacy)},
        )
        [book] = _books(tmp_path, "DS")
        upsert_chunks(client, _chunks("DS", book.source_path, "rag_chunks", 3), legacy)

        adopt(client, settings, "rag_chunks")

        assert alias_target(client, ALIAS) == "rag_chunks" and client.count(ALIAS).count == 3
        adopted = get_build(client, settings, "rag_chunks")
        assert adopted.status == "active"
        assert [(b["title"], b["chunks"]) for b in adopted.books] == [("DS", 3)]
        assert adopted.books[0]["sha256"] is not None  # the file is on this machine
        assert adopted.metadata["chunk_max_tokens"] == settings.chunk_max_tokens
        assert write_target(client, settings) == "rag_chunks"
        # The next rebuild is numbered after it, and replaces it on promotion.
        build(client, settings, corpus_of(client, "rag_chunks"), FakeIngest(client, settings))
        promote(client, settings, "chunks_v1")
        assert rollback(client, settings) == "rag_chunks"

    def test_the_alias_needs_its_own_name(self, client: QdrantClient, tmp_path: Path) -> None:
        legacy = make_settings(tmp_path, qdrant_collection="rag_chunks")
        ensure_collection(client, legacy)
        with pytest.raises(RegistryError):
            adopt(client, legacy, "rag_chunks")


def test_record_book_replaces_a_book_by_file_or_title(
    client: QdrantClient, settings: Settings
) -> None:
    name = write_target(client, settings)
    record_book(client, name, {"title": "PRML", "source_path": "/a.pdf", "sha256": "1"})
    record_book(client, name, {"title": "PRML", "source_path": "/b.pdf", "sha256": "2"})
    record_book(client, name, {"title": "ESL", "source_path": "/c.pdf", "sha256": "3"})
    books = get_build(client, settings, name).books
    assert [(b["title"], b["source_path"]) for b in books] == [
        ("ESL", "/c.pdf"),
        ("PRML", "/b.pdf"),
    ]


def test_builds_are_mirrored_to_index_versions(client: QdrantClient, tmp_path: Path) -> None:
    db_path = tmp_path / "meta.db"
    settings = make_settings(tmp_path, database_url=f"sqlite+aiosqlite:///{db_path.as_posix()}")

    async def create_tables() -> None:
        await (await metadata_store(db_path, settings)).aclose()

    asyncio.run(create_tables())
    books = _first_build(client, settings, tmp_path)
    build(client, settings, books, FakeIngest(client, settings))
    promote(client, settings, "chunks_v2")

    async def rows() -> dict[str, tuple[str, int, int]]:
        database = await metadata_store(db_path, settings)
        repo = IndexVersionRepository(database.sessions)
        found = {}
        for name in ("chunks_v1", "chunks_v2"):
            row = await repo.get(name)
            found[name] = (row.status, row.point_count, len(row.books))
        await database.aclose()
        return found

    assert asyncio.run(rows()) == {
        "chunks_v1": ("retired", 4, 2),
        "chunks_v2": ("active", 4, 2),
    }


def test_build_overrides_apply_to_every_pipeline_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "512")  # restored after the test
    settings = apply_overrides(["chunk_max_tokens=384"])
    assert settings.chunk_max_tokens == 384 and get_settings().chunk_max_tokens == 384
    with pytest.raises(RegistryError):
        apply_overrides(["no_such_setting=1"])
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_the_index_version_follows_the_alias(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    client = AsyncQdrantClient(location=":memory:")
    for name in ("chunks_v1", "chunks_v2"):
        await client.create_collection(name, vectors_config={})

    def point_at(name: str) -> CreateAliasOperation:
        return CreateAliasOperation(
            create_alias=CreateAlias(collection_name=name, alias_name=ALIAS)
        )

    await client.update_collection_aliases(change_aliases_operations=[point_at("chunks_v1")])
    provider = IndexVersionProvider(client, settings)

    before = await provider.state()
    unlink = DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=ALIAS))
    await client.update_collection_aliases(
        change_aliases_operations=[unlink, point_at("chunks_v2")]
    )
    after = await provider.state()

    assert (before.collection, after.collection) == ("chunks_v1", "chunks_v2")
    assert before.version != after.version  # same point count, other build: cache scope moves
