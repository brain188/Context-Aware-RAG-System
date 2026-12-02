"""arXiv papers: sync the catalog (metadata) and add papers to the library (full text).

Two tiers (docs/adr/0006-arxiv-papers-as-a-second-source.md):
- sync_catalog: metadata and abstract of every paper in a category and/or a
  query, submitted in a date window, into the Postgres `papers` table. A few
  requests a day; nothing is embedded. Re-fetching a paper version updates
  its row, so overlapping windows are safe. Needs DATABASE_URL.
- add_to_library: for papers you choose, fetch the license and the PDF, then
  ingest the full text into the serving index build. Their references are cut
  from the chunks and stored on the paper's row. A version already in the
  build is skipped; a newer version replaces the older one's chunks.

CLI (run from the project root; also via `python -m pipeline.ingest arxiv ...`):
    python -m pipeline.papers --ids 1706.03762 2005.11401v4        # add to the library
    python -m pipeline.papers --ids 1706.03762 --metadata-only     # catalog only
    python -m pipeline.papers --category cs.LG                     # daily sync (cron)
    python -m pipeline.papers --category cs.LG --since 2026-11-01 --until 2026-11-30
    python -m pipeline.papers --query 'abs:"retrieval augmented"' --since 2026-11-01
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, TypeVar

from app.config import Settings, get_logger, get_settings
from app.db.engine import Database, create_database
from app.db.repositories import PaperRepository, SourceRepository
from rag_core.papers import InvalidArxivIdError, PaperMetadata
from sqlalchemy.exc import SQLAlchemyError

from pipeline.extractors.structure_parser import cited_arxiv_ids
from pipeline.index_registry import get_build, write_target
from pipeline.sources.arxiv_source import ArxivClient, ArxivError, write_metadata
from pipeline.vector_store import CollectionSchemaError, get_client

logger = get_logger(__name__)

T = TypeVar("T")


class PapersError(RuntimeError):
    """A papers command cannot run as asked; the message says what to do."""


class IngestFn(Protocol):
    """pipeline.ingest.ingest_book."""

    def __call__(self, pdf_path: str | Path, book_title: str, *, paper: PaperMetadata) -> dict: ...


@dataclass
class SyncResult:
    fetched: int
    added: int
    updated: int


@dataclass
class AddResult:
    added: list[str] = field(default_factory=list)  # "<id>v<N>: <chunks> chunks"
    skipped: list[str] = field(default_factory=list)  # already in the build
    failed: list[str] = field(default_factory=list)  # "<id>v<N>: <error>"


def _run_with_database(settings: Settings, action: Callable[[Database], Awaitable[T]]) -> T | None:
    """Run *action* against the metadata store; None when DATABASE_URL is not set."""
    database = create_database(settings)
    if database is None:
        return None

    async def run() -> T:
        try:
            return await action(database)
        finally:
            await database.aclose()

    return asyncio.run(run())


# ---------------------------------------------------------------------------
# Tier 1: the catalog
# ---------------------------------------------------------------------------


def default_since(settings: Settings, today: date | None = None) -> date:
    """Start of the window a sync without --since covers (ARXIV_SYNC_DAYS back)."""
    today = today or datetime.now(timezone.utc).date()
    return today - timedelta(days=settings.arxiv_sync_days)


def sync_catalog(
    arxiv: ArxivClient,
    settings: Settings,
    *,
    category: str | None,
    query: str | None,
    since: date,
    until: date | None = None,
    limit: int | None = None,
) -> SyncResult:
    """Fetch every matching paper's metadata into the `papers` table.

    Raises:
        PapersError: if DATABASE_URL is not set (the catalog lives in Postgres).
        ArxivError, ValueError: if arXiv fails or the window/category is invalid.
        SQLAlchemyError: if the database fails.
    """
    if settings.database_url is None:
        raise PapersError(
            "The paper catalog lives in Postgres: set DATABASE_URL (infra/.env) and run "
            "`make migrate`. `--ids` adds papers to the library without it."
        )
    papers = list(
        arxiv.search(category=category, query=query, since=since, until=until, limit=limit)
    )

    async def store(database: Database) -> tuple[int, int]:
        return await PaperRepository(database.sessions).upsert_many(papers)

    added, updated = _run_with_database(settings, store) or (0, 0)
    logger.info(
        "arXiv sync: fetched=%d new=%d refreshed=%d (category=%s query=%s since=%s)",
        len(papers),
        added,
        updated,
        category,
        query,
        since,
    )
    return SyncResult(fetched=len(papers), added=added, updated=updated)


def catalog_ids(arxiv: ArxivClient, settings: Settings, ids: list[str]) -> SyncResult:
    """Fetch *ids*' metadata into the catalog only (no download, no embedding)."""
    if settings.database_url is None:
        raise PapersError("--metadata-only stores into the catalog: set DATABASE_URL.")
    papers = arxiv.fetch(ids)

    async def store(database: Database) -> tuple[int, int]:
        return await PaperRepository(database.sessions).upsert_many(papers)

    added, updated = _run_with_database(settings, store) or (0, 0)
    return SyncResult(fetched=len(papers), added=added, updated=updated)


# ---------------------------------------------------------------------------
# Tier 2: the library
# ---------------------------------------------------------------------------


def _in_build(settings: Settings) -> set[str]:
    """source_ids of the papers already in the build that ingest writes to."""
    client = get_client(settings)
    target = write_target(client, settings)
    return {str(b.get("source_id")) for b in get_build(client, settings, target).books}


def _record_library_paper(
    settings: Settings, paper: PaperMetadata, pdf: Path, summary: dict[str, Any]
) -> None:
    """sources + papers rows for a paper now in the library; best effort."""
    references = list(summary.get("references") or [])
    sha256 = summary.get("sha256")

    async def record(database: Database) -> None:
        source_id = None
        if sha256:
            source = await SourceRepository(database.sessions).upsert(
                type="paper",
                title=paper.title,
                uri=paper.abs_url,
                content_hash=sha256,
                authors=paper.authors,
                license=paper.license,
            )
            await SourceRepository(database.sessions).set_status(source.id, "ingested")
            source_id = source.id
        await PaperRepository(database.sessions).mark_in_library(
            paper,
            source_id=source_id,
            references=references,
            cited_arxiv_ids=cited_arxiv_ids(references),
        )

    try:
        _run_with_database(settings, record)
    except (SQLAlchemyError, OSError) as exc:
        logger.warning(
            "Paper %s is indexed, but its catalog rows were not written (%s: %s).",
            paper.versioned_id,
            type(exc).__name__,
            exc,
        )


def add_to_library(
    arxiv: ArxivClient,
    settings: Settings,
    ids: list[str],
    ingest: IngestFn,
    *,
    force: bool = False,
    indexed: set[str] | None = None,
) -> AddResult:
    """Download, ingest and catalog each paper; a failure skips to the next paper.

    Args:
        ids: arXiv ids, with or without version (without: the latest).
        ingest: pipeline.ingest.ingest_book.
        force: re-ingest a version that is already in the build.
        indexed: source_ids already in the build (default: read from Qdrant).

    Raises:
        InvalidArxivIdError, ArxivError: if an id is malformed or unknown to arXiv.
    """
    papers = arxiv.fetch(ids)
    indexed = _in_build(settings) if indexed is None else indexed
    result = AddResult()
    max_bytes = settings.ingest_max_upload_mb * 1024 * 1024
    for paper in papers:
        name = paper.versioned_id
        if paper.source_id in indexed and not force:
            logger.info("%s is already in the library; skipped (--force re-ingests).", name)
            result.skipped.append(name)
            continue
        try:
            paper = paper.model_copy(update={"license": arxiv.fetch_license(paper.arxiv_id)})
            pdf = arxiv.download_pdf(paper, settings.arxiv_papers_dir, max_bytes)
            write_metadata(pdf, paper)  # an index rebuild re-ingests from these two files
            summary = ingest(pdf, paper.title, paper=paper)
        except (ArxivError, CollectionSchemaError, OSError, ValueError) as exc:
            logger.error("Could not add %s: %s", name, exc)
            result.failed.append(f"{name}: {exc}")
            continue
        if summary.get("status") != "ok":
            result.failed.append(f"{name}: {summary.get('detail') or 'see the log'}")
            continue
        _record_library_paper(settings, paper, pdf, summary)
        result.added.append(f"{name}: {summary['chunks_indexed']} chunks, '{paper.title}'")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {text!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.ingest arxiv",
        description="arXiv papers: add chosen papers to the library (full text), or sync "
        "metadata and abstracts of a category or query into the catalog.",
    )
    parser.add_argument("--ids", nargs="+", metavar="ID", help="papers to add, e.g. 1706.03762v7")
    parser.add_argument("--category", help="sync a category's new papers, e.g. cs.LG")
    parser.add_argument("--query", help="arXiv search syntax, e.g. 'abs:\"retrieval augmented\"'")
    parser.add_argument("--since", type=_date, help="submitted on or after (default: a few days)")
    parser.add_argument("--until", type=_date, help="submitted on or before (default: today)")
    parser.add_argument("--limit", type=int, help="stop after this many papers")
    parser.add_argument("--metadata-only", action="store_true", help="--ids into the catalog only")
    parser.add_argument("--force", action="store_true", help="re-ingest versions already indexed")
    return parser


def cli(argv: list[str] | None = None) -> int:
    """Run the arxiv command; return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ids and (args.category or args.query or args.since or args.until):
        parser.error("--ids adds named papers; --category/--query/--since/--until sync a window")
    if not args.ids and not (args.category or args.query):
        parser.error("give --ids, or --category and/or --query")
    if args.metadata_only and not args.ids:
        parser.error("--metadata-only goes with --ids (a sync is always metadata only)")
    settings = get_settings()
    try:
        with ArxivClient(settings) as arxiv:
            if args.ids and args.metadata_only:
                result = catalog_ids(arxiv, settings, args.ids)
                print(f"Catalog: {result.added} new, {result.updated} refreshed.")
                return 0
            if args.ids:
                from pipeline.ingest import ingest_book  # heavy imports (torch) only here

                added = add_to_library(arxiv, settings, args.ids, ingest_book, force=args.force)
                for line in added.added:
                    print(f"  added    {line}")
                for line in added.skipped:
                    print(f"  skipped  {line} (already in the library)")
                for line in added.failed:
                    print(f"  FAILED   {line}")
                return 1 if added.failed else 0
            since = args.since or default_since(settings)
            synced = sync_catalog(
                arxiv,
                settings,
                category=args.category,
                query=args.query,
                since=since,
                until=args.until,
                limit=args.limit,
            )
            print(
                f"Synced {synced.fetched} papers submitted since {since}: "
                f"{synced.added} new, {synced.updated} refreshed."
            )
            return 0
    except (PapersError, ArxivError, InvalidArxivIdError, ValueError, SQLAlchemyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
