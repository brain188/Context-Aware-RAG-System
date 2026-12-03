"""Versioned index builds behind one alias: build, compare, promote, roll back.

Each build is its own Qdrant collection, named <QDRANT_COLLECTION_PREFIX><N>
(chunks_v1, chunks_v2, ...). The app only queries QDRANT_COLLECTION, an alias
pointing at one build. A rebuild (new chunk size, new embedder, changed
chunker) fills a new collection while the old one keeps serving. Promoting
then moves the alias in one atomic request, and rolling back moves it back.
Nothing is deleted until you drop a build.

Qdrant is the source of truth. Each build records itself in its collection
metadata:
- the embedder, BM25 and chunking stamps (app/services/index_version.py);
- its status: building, ready, failed or retired;
- the documents it holds (books and papers), with each file's sha256;
- a corpus manifest hash and a chunking config hash;
- when it was created and promoted, and which build it replaced.
When DATABASE_URL is set, the same record is mirrored to the Postgres
`index_versions` table, so query_logs can be joined to the build that
answered. A database outage only skips the mirror.

CLI (run from the project root):
    python -m pipeline.index_registry list
    python -m pipeline.index_registry build --set chunk_max_tokens=384   # same books, new chunks
    python -m pipeline.index_registry build --books books.json           # [{"path", "title"}]
A rebuild re-ingests papers too: their arXiv metadata is read from the .json
saved next to each PDF (pipeline/sources/arxiv_source.py).
    python -m evaluation.run_eval --set qdrant_collection=chunks_v2      # compare before promoting
    python -m pipeline.index_registry promote chunks_v2
    python -m pipeline.index_registry rollback
    python -m pipeline.index_registry adopt rag_chunks                   # version an existing one
    python -m pipeline.index_registry drop chunks_v1
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from app.config import Settings, get_logger, get_settings
from app.db.engine import create_database
from app.db.repositories import IndexVersionRepository
from app.services.index_version import (
    BUILD_DOCUMENTS_KEY,
    CHUNK_SCHEMA_KEY,
    chunking_stamp,
    embedder_stamp,
    index_stamp,
    sparse_stamp_problems,
    stamp_problems,
)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
)
from rag_core.papers import PaperMetadata

from pipeline.sources.arxiv_source import read_metadata
from pipeline.vector_store import ensure_collection, get_client

logger = get_logger(__name__)

# Collection metadata keys written by the registry (next to the stamps).
STATUS_KEY = "build_status"  # building | ready | failed | retired ("active" = the alias target)
VERSION_KEY = "index_version"
BOOKS_KEY = BUILD_DOCUMENTS_KEY  # the documents in the build: books and papers
MANIFEST_KEY = "corpus_manifest_hash"
CHUNKING_HASH_KEY = "chunking_config_hash"
CREATED_KEY = "created_at"
PROMOTED_KEY = "promoted_at"
PROMOTED_FROM_KEY = "promoted_from"


class RegistryError(RuntimeError):
    """An index operation was refused or failed; the message says what to do."""


class IngestFn(Protocol):
    """pipeline.ingest.ingest_book: ingest one PDF into *collection*, return its summary."""

    def __call__(
        self,
        pdf_path: str | Path,
        book_title: str,
        *,
        collection: str,
        paper: PaperMetadata | None = None,
    ) -> dict: ...


@dataclass(frozen=True)
class BookSource:
    """One document of a corpus: the file and the title its chunks carry.

    *arxiv_id* is set for a paper; its metadata is read from beside the PDF when building.
    """

    title: str
    source_path: str
    arxiv_id: str | None = None


@dataclass
class IndexBuild:
    """One build as Qdrant has it."""

    name: str
    metadata: dict[str, Any]
    points: int
    active: bool = False
    books: list[dict[str, Any]] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.active:
            return "active"
        return str(self.metadata.get(STATUS_KEY, "ready"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_sha256(path: str | Path) -> str | None:
    """sha256 of the file's bytes, or None when it is not on this machine."""
    file = Path(path)
    if not file.is_file():
        return None
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def chunking_config_hash(settings: Settings) -> str:
    """Hash of everything that decides how text is cut into chunks."""
    return _sha256_json({**chunking_stamp(settings), **embedder_stamp(settings)})


def corpus_manifest_hash(books: list[dict[str, Any]]) -> str:
    """Hash of which documents are in a build: title + file content, order-free."""
    return _sha256_json(sorted((b.get("title"), b.get("sha256")) for b in books))


# ---------------------------------------------------------------------------
# Reading the registry
# ---------------------------------------------------------------------------


def alias_target(client: QdrantClient, alias: str) -> str | None:
    """The collection *alias* points at, or None when it is not an alias."""
    aliases = client.get_aliases().aliases
    return next((a.collection_name for a in aliases if a.alias_name == alias), None)


def _metadata(client: QdrantClient, name: str) -> dict[str, Any]:
    return dict(client.get_collection(name).config.metadata or {})


def _set_metadata(client: QdrantClient, name: str, updates: dict[str, Any]) -> None:
    client.update_collection(name, metadata={**_metadata(client, name), **updates})


def _build_number(name: str, prefix: str) -> int | None:
    match = re.fullmatch(re.escape(prefix) + r"(\d+)", name)
    return int(match.group(1)) if match else None


def get_build(client: QdrantClient, settings: Settings, name: str) -> IndexBuild:
    """The build *name*.

    Raises:
        RegistryError: if no collection has that name.
    """
    if not client.collection_exists(name):
        raise RegistryError(f"No index build named '{name}'. `list` shows the builds.")
    metadata = _metadata(client, name)
    return IndexBuild(
        name=name,
        metadata=metadata,
        points=client.count(name, exact=True).count,
        active=alias_target(client, settings.qdrant_collection) == name,
        books=list(metadata.get(BOOKS_KEY, [])),
    )


def list_builds(client: QdrantClient, settings: Settings) -> list[IndexBuild]:
    """Every build: collections named <prefix><N>, plus the alias target if named otherwise."""
    prefix = settings.qdrant_collection_prefix
    names = {
        c.name
        for c in client.get_collections().collections
        if _build_number(c.name, prefix) is not None
    }
    if (active := alias_target(client, settings.qdrant_collection)) is not None:
        names.add(active)  # an adopted collection keeps its own name

    def order(name: str) -> tuple[int, str]:
        return (_build_number(name, prefix) or 0, name)

    return [get_build(client, settings, name) for name in sorted(names, key=order)]


def next_build_name(client: QdrantClient, settings: Settings) -> str:
    """<prefix><N+1>, N being the highest build number in use."""
    prefix = settings.qdrant_collection_prefix
    numbers = [_build_number(c.name, prefix) or 0 for c in client.get_collections().collections]
    return f"{prefix}{max(numbers, default=0) + 1}"


def corpus_of(client: QdrantClient, name: str) -> list[BookSource]:
    """The books in a build: from its metadata, or from its points if it has none recorded."""
    recorded = _metadata(client, name).get(BOOKS_KEY)
    if recorded:
        return [BookSource(b["title"], b["source_path"], b.get("arxiv_id")) for b in recorded]
    return [BookSource(title, path) for path, (title, _) in _books_in_points(client, name).items()]


def _books_in_points(client: QdrantClient, name: str) -> dict[str, tuple[str, int]]:
    """source_path -> (book title, chunk count), read from the payloads."""
    books: dict[str, tuple[str, int]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            name, limit=256, offset=offset, with_payload=["book", "source_path"]
        )
        for point in points:
            payload = point.payload or {}
            path = str(payload.get("source_path", ""))
            title, count = books.get(path, (str(payload.get("book", "")), 0))
            books[path] = (title, count + 1)
        if offset is None:
            return books


# ---------------------------------------------------------------------------
# Writing builds
# ---------------------------------------------------------------------------


def create_build(client: QdrantClient, settings: Settings, name: str, status: str) -> None:
    """Create the empty collection *name*, stamped with *settings* and the build record."""
    if client.collection_exists(name):
        raise RegistryError(f"Collection '{name}' already exists.")
    ensure_collection(client, settings.model_copy(update={"qdrant_collection": name}))
    _set_metadata(
        client,
        name,
        {
            **index_stamp(settings),
            VERSION_KEY: name,
            STATUS_KEY: status,
            CREATED_KEY: _now(),
            CHUNKING_HASH_KEY: chunking_config_hash(settings),
            BOOKS_KEY: [],
            MANIFEST_KEY: corpus_manifest_hash([]),
        },
    )
    logger.info("Created index build '%s' (%s).", name, status)


def write_target(client: QdrantClient, settings: Settings) -> str:
    """The collection an ingest of one book writes to: the build the app is serving.

    QDRANT_COLLECTION may be an alias (its target), a plain collection (itself,
    unversioned), or nothing yet: then the first build is created and the alias
    pointed at it, so a fresh install is versioned from its first book.
    """
    alias = settings.qdrant_collection
    if (target := alias_target(client, alias)) is not None:
        return target
    if client.collection_exists(alias):
        return alias
    name = next_build_name(client, settings)
    create_build(client, settings, name, status="ready")
    _move_alias(client, alias, name)
    logger.info("Pointed alias '%s' at the first index build '%s'.", alias, name)
    return name


def record_book(client: QdrantClient, name: str, book: dict[str, Any]) -> None:
    """Add or replace *book* ({title, source_path, sha256, chunks, ...}) in the build's record.

    The entry it replaces is the one ingest replaced the chunks of: a book with the same
    file or title, or a paper with the same arXiv id (any version).
    """

    def replaced(entry: dict[str, Any]) -> bool:
        if book.get("arxiv_id"):
            return entry.get("arxiv_id") == book["arxiv_id"] or (
                entry.get("source_path") == book["source_path"]
            )
        if entry.get("type") == "paper":
            return entry.get("source_path") == book["source_path"]
        return entry.get("source_path") == book["source_path"] or (
            entry.get("title") == book["title"]
        )

    books = [b for b in _metadata(client, name).get(BOOKS_KEY, []) if not replaced(b)]
    books.append(book)
    books.sort(key=lambda b: str(b.get("title")))
    _set_metadata(client, name, {BOOKS_KEY: books, MANIFEST_KEY: corpus_manifest_hash(books)})


def build(
    client: QdrantClient,
    settings: Settings,
    books: list[BookSource],
    ingest: IngestFn,
) -> IndexBuild:
    """Ingest *books* into a new build with *settings*; the alias does not move.

    Raises:
        RegistryError: if a file is missing, or a book fails; the build is marked failed
            and left for inspection (`drop` removes it).
    """
    if not books:
        raise RegistryError("No books to build from.")
    missing = [b.source_path for b in books if not Path(b.source_path).is_file()]
    if missing:
        raise RegistryError(f"Files not found on this machine: {', '.join(missing)}")
    papers = _paper_metadata(books)
    name = next_build_name(client, settings)
    create_build(client, settings, name, status="building")
    mirror_build(client, settings, name)
    try:
        for book in books:
            paper = papers.get(book.source_path)
            if paper is not None:
                summary = ingest(book.source_path, book.title, collection=name, paper=paper)
            else:
                summary = ingest(book.source_path, book.title, collection=name)
            if summary.get("status") != "ok":
                raise RegistryError(
                    f"'{book.title}' failed: {summary.get('detail') or 'see the log'}"
                )
    except BaseException:
        _set_metadata(client, name, {STATUS_KEY: "failed"})
        mirror_build(client, settings, name)
        logger.error("Index build '%s' failed; it was not promoted.", name)
        raise
    _set_metadata(client, name, {STATUS_KEY: "ready"})
    mirror_build(client, settings, name)
    result = get_build(client, settings, name)
    logger.info("Index build '%s' ready: %d books, %d points.", name, len(books), result.points)
    return result


def _paper_metadata(books: list[BookSource]) -> dict[str, PaperMetadata]:
    """source_path -> metadata of each paper in *books*, read from beside its PDF.

    Raises:
        RegistryError: if a paper's metadata file is missing.
    """
    found: dict[str, PaperMetadata] = {}
    missing: list[str] = []
    for book in books:
        if book.arxiv_id is None:
            continue
        paper = read_metadata(Path(book.source_path))
        if paper is None:
            missing.append(book.source_path)
        else:
            found[book.source_path] = paper
    if missing:
        raise RegistryError(
            "No arXiv metadata (.json) next to: " + ", ".join(missing) + ". Re-add those "
            "papers with `python -m pipeline.ingest arxiv --ids ...`."
        )
    return found


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


def _move_alias(client: QdrantClient, alias: str, target: str) -> None:
    """Point *alias* at *target* in one request: queries see one build or the other."""
    operations: list[CreateAliasOperation | DeleteAliasOperation] = []
    if alias_target(client, alias) is not None:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
    operations.append(
        CreateAliasOperation(create_alias=CreateAlias(collection_name=target, alias_name=alias))
    )
    client.update_collection_aliases(change_aliases_operations=operations)


def _require_alias(client: QdrantClient, settings: Settings) -> str:
    alias = settings.qdrant_collection
    if alias_target(client, alias) is None and client.collection_exists(alias):
        raise RegistryError(
            f"QDRANT_COLLECTION='{alias}' is a collection, not an alias. Set "
            "QDRANT_COLLECTION=chunks_active in infra/.env, then "
            f"`python -m pipeline.index_registry adopt {alias}`."
        )
    return alias


def promotion_problems(
    candidate: IndexBuild, current: IndexBuild | None, settings: Settings
) -> list[str]:
    """Why *candidate* should not serve queries now (empty: safe to promote)."""
    problems = []
    if candidate.status not in ("ready", "retired"):
        problems.append(f"its status is '{candidate.status}', not ready")
    if candidate.points == 0:
        problems.append("it holds no chunks")
    problems += [
        f"the app would refuse it: {p} (update infra/.env, then promote and restart the API)"
        for p in stamp_problems(candidate.metadata, settings)
    ]
    problems += [
        f"keyword search: {p}" for p in sparse_stamp_problems(candidate.metadata, settings)
    ]
    if current is not None:
        have = {b.get("title") for b in candidate.books}
        lost = sorted(str(b.get("title")) for b in current.books if b.get("title") not in have)
        if lost:
            problems.append(f"books in '{current.name}' it lacks: {', '.join(lost)}")
    return problems


def promote(
    client: QdrantClient, settings: Settings, name: str, *, force: bool = False
) -> str | None:
    """Point the alias at build *name*; return the build it pointed at before.

    Raises:
        RegistryError: if the build is unsafe to serve (unless *force*), or the alias
            name is taken by a plain collection.
    """
    alias = _require_alias(client, settings)
    candidate = get_build(client, settings, name)
    previous = alias_target(client, alias)
    if previous == name:
        logger.info("'%s' already serves queries; nothing to do.", name)
        return previous
    current = get_build(client, settings, previous) if previous else None
    problems = promotion_problems(candidate, current, settings)
    if problems and not force:
        raise RegistryError(
            f"Not promoting '{name}': " + "; ".join(problems) + ". (--force overrides.)"
        )
    for problem in problems:
        logger.warning("Promoting '%s' anyway: %s", name, problem)
    _move_alias(client, alias, name)
    _set_metadata(client, name, {PROMOTED_KEY: _now(), PROMOTED_FROM_KEY: previous})
    if previous:
        _set_metadata(client, previous, {STATUS_KEY: "retired"})
        mirror_build(client, settings, previous)
    mirror_build(client, settings, name, active=True)
    logger.info("Alias '%s' moved: %s -> %s.", alias, previous or "(none)", name)
    return previous


def rollback(client: QdrantClient, settings: Settings) -> str:
    """Point the alias back at the build the active one replaced; return its name.

    The corpus check is skipped (a rollback is for emergencies); the embedder check is not.

    Raises:
        RegistryError: if there is nothing to roll back to.
    """
    alias = _require_alias(client, settings)
    active = alias_target(client, alias)
    if active is None:
        raise RegistryError(f"Alias '{alias}' points at nothing; there is nothing to roll back.")
    previous = _metadata(client, active).get(PROMOTED_FROM_KEY)
    if not previous or not client.collection_exists(previous):
        raise RegistryError(
            f"'{active}' records no earlier build that still exists; promote one by name."
        )
    candidate = get_build(client, settings, previous)
    problems = promotion_problems(candidate, None, settings)
    if problems:
        raise RegistryError(f"Not rolling back to '{previous}': {'; '.join(problems)}.")
    _move_alias(client, alias, previous)
    # The rolled-back build keeps its own promoted_from, so rolling back twice walks history.
    _set_metadata(client, active, {STATUS_KEY: "retired"})
    mirror_build(client, settings, active)
    mirror_build(client, settings, previous, active=True)
    logger.info("Rolled back alias '%s': %s -> %s.", alias, active, previous)
    return previous


def adopt(client: QdrantClient, settings: Settings, name: str) -> None:
    """Put an existing, unversioned collection behind the alias, with no copy.

    Records what it can: the books from its payloads (with file hashes where the files
    are here), and the configured embedder and chunking where the collection has none.

    Raises:
        RegistryError: if the collection is missing or the alias is in use.
    """
    alias = _require_alias(client, settings)
    if alias == name:
        raise RegistryError("The alias needs a name of its own; set QDRANT_COLLECTION first.")
    if not client.collection_exists(name):
        raise RegistryError(f"No collection named '{name}'.")
    if (target := alias_target(client, alias)) is not None:
        raise RegistryError(f"Alias '{alias}' already points at '{target}'; use promote.")
    metadata = _metadata(client, name)
    updates: dict[str, Any] = {VERSION_KEY: name, STATUS_KEY: "ready"}
    for stamp, label in ((embedder_stamp, "embedder"), (chunking_stamp, "chunking")):
        missing = {k: v for k, v in stamp(settings).items() if k not in metadata}
        if missing:
            updates.update(missing)
            logger.warning(
                "'%s' recorded no %s; recorded the configured %s as how it was built. "
                "`python -m pipeline.verify_index` checks the embedder against the vectors.",
                name,
                label,
                missing,
            )
    books = [
        {"title": title, "source_path": path, "sha256": file_sha256(path), "chunks": count}
        for path, (title, count) in sorted(_books_in_points(client, name).items())
    ]
    updates[BOOKS_KEY] = books
    updates[MANIFEST_KEY] = corpus_manifest_hash(books)
    updates[CHUNKING_HASH_KEY] = chunking_config_hash(settings)
    updates[CREATED_KEY] = metadata.get(CREATED_KEY) or _now()
    _set_metadata(client, name, updates)
    _move_alias(client, alias, name)
    mirror_build(client, settings, name, active=True)
    logger.info("Adopted '%s' (%d books) behind alias '%s'.", name, len(books), alias)


def drop(client: QdrantClient, settings: Settings, name: str, *, force: bool = False) -> None:
    """Delete build *name*.

    Raises:
        RegistryError: if it serves queries, or it is the rollback target (unless *force*).
    """
    get_build(client, settings, name)  # raises if missing
    active = alias_target(client, settings.qdrant_collection)
    if active == name:
        raise RegistryError(f"'{name}' serves queries; promote another build first.")
    if active and _metadata(client, active).get(PROMOTED_FROM_KEY) == name and not force:
        raise RegistryError(f"'{name}' is the rollback target of '{active}'. (--force drops it.)")
    client.delete_collection(name)
    _mirror(settings, lambda repo: _retire_row(repo, name))
    logger.info("Dropped index build '%s'.", name)


# ---------------------------------------------------------------------------
# Postgres mirror (index_versions)
# ---------------------------------------------------------------------------


def _mirror(
    settings: Settings, action: Callable[[IndexVersionRepository], Awaitable[None]]
) -> None:
    """Run *action* against index_versions; skipped without DATABASE_URL, logged on failure."""
    database = create_database(settings)
    if database is None:
        return

    async def run() -> None:
        try:
            await action(IndexVersionRepository(database.sessions))
        finally:
            await database.aclose()

    try:
        asyncio.run(run())
    except Exception as exc:
        # Qdrant holds the record; the table is a copy for joins and can be refreshed later.
        logger.warning(
            "index_versions not updated (%s: %s); Qdrant has the build record.",
            type(exc).__name__,
            exc,
        )


async def _retire_row(repo: IndexVersionRepository, name: str) -> None:
    if await repo.get(name) is not None:
        await repo.upsert(name, status="retired")


def row_fields(build_: IndexBuild) -> dict[str, Any]:
    """index_versions columns for a build, from its Qdrant record."""
    md = build_.metadata
    return {
        "collection": build_.name,
        "embedder_model": str(md.get("embedding_model", "")),
        "embedder_dimension": int(md.get("embedding_dimension", 0)),
        "chunking_config_hash": str(md.get(CHUNKING_HASH_KEY, "")),
        "corpus_manifest_hash": str(md.get(MANIFEST_KEY, "")),
        "schema_version": int(md.get(CHUNK_SCHEMA_KEY, 0)),
        "point_count": build_.points,
        "status": "ready" if build_.status == "active" else build_.status,
        "config": {
            k: v
            for k, v in md.items()
            if k not in (BOOKS_KEY, STATUS_KEY, PROMOTED_KEY, PROMOTED_FROM_KEY)
        },
        "books": build_.books,
    }


def mirror_build(
    client: QdrantClient, settings: Settings, name: str, *, active: bool = False
) -> None:
    """Copy build *name*'s record to index_versions (and mark it the active one when *active*)."""
    if settings.database_url is None:
        return
    build_ = get_build(client, settings, name)
    fields = row_fields(build_)

    async def action(repo: IndexVersionRepository) -> None:
        existing = await repo.get(name)
        if existing is not None and existing.status == "active" and not active:
            fields["status"] = "active"  # an ingest into the live build keeps it active
        await repo.upsert(name, **fields)
        if active:
            await repo.promote(name)

    _mirror(settings, action)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def apply_overrides(pairs: list[str]) -> Settings:
    """Apply NAME=VALUE settings for this process and return the resulting Settings.

    They are set as environment variables (which beat infra/.env), so every stage of
    the ingest pipeline, which reads get_settings(), builds with them.

    Raises:
        RegistryError: for an unknown setting; pydantic.ValidationError for a bad value.
    """
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or name.lower() not in Settings.model_fields:
            raise RegistryError(f"--set {pair!r}: expected NAME=VALUE with a known setting")
        os.environ[name.upper()] = value
    get_settings.cache_clear()
    return get_settings()


def _books_from_file(path: Path) -> list[BookSource]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [BookSource(e["title"], str(Path(e["path"]).resolve())) for e in entries]


def _print_builds(builds: list[IndexBuild]) -> None:
    if not builds:
        print("No index builds yet. Ingest a book, or `adopt` an existing collection.")
        return
    print(f"{'build':<14} {'status':<9} {'points':>7}  {'chunks':<10} {'books':>5}  created")
    for b in builds:
        md = b.metadata
        chunks = f"{md.get('chunk_max_tokens', '?')}/{md.get('chunk_overlap_tokens', '?')}"
        marker = "*" if b.active else " "
        print(
            f"{marker}{b.name:<13} {b.status:<9} {b.points:>7}  {chunks:<10} "
            f"{len(b.books):>5}  {str(md.get(CREATED_KEY, '?'))[:16]}"
        )
    print("\n* serves queries.  chunks = CHUNK_MAX_TOKENS/CHUNK_OVERLAP_TOKENS.")


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build, promote and roll back index versions.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every build and which one serves queries")
    build_cmd = commands.add_parser("build", help="ingest the books into a new build")
    build_cmd.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    build_cmd.add_argument("--books", type=Path, help='JSON list of {"path", "title"}')
    build_cmd.add_argument("--promote", action="store_true", help="promote it when it is ready")
    for command, text in (("promote", "serve queries from BUILD"), ("drop", "delete BUILD")):
        sub = commands.add_parser(command, help=text)
        sub.add_argument("build")
        sub.add_argument("--force", action="store_true")
    commands.add_parser("rollback", help="serve queries from the build the active one replaced")
    adopt_cmd = commands.add_parser("adopt", help="put an existing collection behind the alias")
    adopt_cmd.add_argument("collection")
    args = parser.parse_args()

    try:
        settings = apply_overrides(args.set) if args.command == "build" else get_settings()
        client = get_client(settings)
        if args.command == "list":
            _print_builds(list_builds(client, settings))
        elif args.command == "build":
            if args.books:
                books = _books_from_file(args.books)
            else:
                active = alias_target(client, settings.qdrant_collection)
                if active is None:
                    raise RegistryError("No active build to copy the books from; pass --books.")
                books = corpus_of(client, active)
            from pipeline.ingest import ingest_book  # heavy imports (torch) only when building

            result = build(client, settings, books, ingest_book)
            if args.promote:
                promote(client, settings, result.name)
            else:
                print(
                    f"\nBuilt '{result.name}' ({result.points} points). Compare, then promote:\n"
                    f"  python -m evaluation.run_eval --set qdrant_collection={result.name}\n"
                    f"  python -m pipeline.index_registry promote {result.name}"
                )
        elif args.command == "promote":
            previous = promote(client, settings, args.build, force=args.force)
            print(f"'{args.build}' serves queries (was {previous or 'none'}).")
        elif args.command == "rollback":
            print(f"'{rollback(client, settings)}' serves queries again.")
        elif args.command == "adopt":
            adopt(client, settings, args.collection)
            print(f"'{args.collection}' serves queries through '{settings.qdrant_collection}'.")
        elif args.command == "drop":
            drop(client, settings, args.build, force=args.force)
            print(f"Dropped '{args.build}'.")
    except RegistryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
