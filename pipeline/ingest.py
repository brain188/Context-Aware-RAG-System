"""Offline ingestion pipeline entrypoint.

Orchestrates the full flow for one or more PDF books, or an arXiv paper:
    raw PDFs → extract → parse structure → preprocess → chunk →
    deduplicate → embed → upsert into Qdrant (dense + BM25 sparse vectors).

Idempotent per document: re-ingesting upserts the new chunks, then deletes the
document's older points (a book's by source_path or title, a paper's by arXiv
id, so a new version replaces the old), so chunks are never duplicated and a
failed upload leaves the previous version queryable.

A book goes into the index build the app is serving (the collection behind the
QDRANT_COLLECTION alias), unless a build is named: pipeline/index_registry.py
names a new one when it rebuilds every book. Either way the build records the
book (title, path, file sha256, chunk count) in its metadata.

CLI usage (run from the project root):
    python -m pipeline.ingest --path /books/prml.pdf --title "PRML"
    python -m pipeline.ingest --path /books/           # ingest all PDFs in folder
    python -m pipeline.ingest arxiv --ids 1706.03762 2005.11401   # papers: see pipeline/papers.py
    python -m pipeline.ingest arxiv --category cs.LG --since 2026-11-28
"""

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from app.config import get_logger, get_settings
from rag_core.papers import PaperMetadata

from pipeline.chunker import chunk_document, link_neighbours, stamp_source
from pipeline.deduplicator import deduplicate
from pipeline.embedder import embed_chunks
from pipeline.extractors.pdf_extractor import extract_pdf
from pipeline.extractors.structure_parser import parse_paper_structure, parse_structure
from pipeline.index_registry import file_sha256, mirror_build, record_book, write_target
from pipeline.preprocessor import preprocess_document
from pipeline.vector_store import delete_book_chunks, ensure_collection, get_client, upsert_chunks

logger = get_logger(__name__)

# Called with (stage, overall progress 0..1) as ingest moves on; the worker stores it.
StageCallback = Callable[[str, float], None]

# Where each stage starts, as a fraction of the whole ingest. Embedding dominates on CPU,
# so it spans most of the range and advances per batch.
_STAGE_START = {
    "extract": 0.0,
    "structure": 0.10,
    "chunk": 0.15,
    "dedup": 0.20,
    "embed": 0.22,
    "upload": 0.90,
    "finalize": 0.97,
}


# ---------------------------------------------------------------------------
# Public ingest function
# ---------------------------------------------------------------------------


def ingest_book(
    pdf_path: str | Path,
    book_title: str,
    *,
    collection: str | None = None,
    on_stage: StageCallback | None = None,
    paper: PaperMetadata | None = None,
) -> dict:
    """Run the full ingestion pipeline for one PDF: a book, or with *paper*, an arXiv paper.

    Args:
        pdf_path: Path to the PDF file.
        book_title: Human-readable title used as the document's metadata key.
        collection: The index build to write to; None = the one serving queries.
        on_stage: Told each stage and the overall progress; must not raise.
        paper: The paper's arXiv metadata. Its sections are parsed as a paper's, its
            references kept out of the chunks, and its chunks carry the metadata.

    Returns:
        Summary dict: book_title, chunks_indexed, chunks_skipped_duplicate,
        elapsed_seconds, status ("ok" | "error"), collection, source_id, references
        (a paper's reference list, else []), and optional detail.

    Raises:
        CollectionSchemaError: if the build was made with another embedder, BM25
            tokenizer, or chunking (its chunks would mix with these).
    """
    start = time.perf_counter()

    def stage(name: str, within: float = 0.0) -> None:
        if on_stage is not None:
            names = list(_STAGE_START)
            begin = _STAGE_START[name]
            nxt = names.index(name) + 1
            end = _STAGE_START[names[nxt]] if nxt < len(names) else 1.0
            on_stage(name, round(begin + (end - begin) * within, 3))

    # Absolute, so CLI and API ingests of the same file share one source_path key.
    pdf_path = Path(pdf_path).resolve()
    logger.info("Ingest started: book='%s' path='%s'", book_title, pdf_path)

    # Connect before the slow embedding step so store/auth/schema problems fail in seconds.
    settings = get_settings()
    client = get_client(settings)
    target = collection or write_target(client, settings)
    # Every write below goes to the build itself, never through the alias.
    build_settings = settings.model_copy(update={"qdrant_collection": target})
    ensure_collection(client, build_settings)

    sha256 = file_sha256(pdf_path) or ""
    source_id = paper.source_id if paper else f"book:{sha256[:16]}"

    stage("extract")
    extracted = extract_pdf(pdf_path)
    stage("structure")
    if paper is not None:
        parsed = parse_paper_structure(extracted, book_title, paper.abstract or None)
    else:
        parsed = parse_structure(extracted, book_title)
    cleaned = preprocess_document(parsed)
    stage("chunk")
    chunks = chunk_document(cleaned)

    if not chunks:
        logger.warning("No chunks produced for '%s' — aborting ingest.", book_title)
        return {
            "book_title": book_title,
            "chunks_indexed": 0,
            "chunks_skipped_duplicate": 0,
            "elapsed_seconds": time.perf_counter() - start,
            "status": "error",
            "detail": "No chunks produced",
            "collection": target,
            "source_id": source_id,
            "references": [],
        }

    stage("dedup")
    total_before_dedup = len(chunks)
    chunks = deduplicate(chunks)
    skipped = total_before_dedup - len(chunks)
    link_neighbours(chunks)  # again: deduplication may have dropped a neighbour
    stamp_source(chunks, source_id=source_id, index_version=target, paper=paper)

    stage("embed")
    chunks = embed_chunks(chunks, on_progress=lambda done: stage("embed", done))

    # New chunks first, then drop the old ones: a failed upload keeps the previous version.
    stage("upload")
    written = upsert_chunks(client, chunks, build_settings)
    delete_book_chunks(
        client,
        str(pdf_path),
        book_title,
        build_settings,
        keep_ids=written,
        arxiv_id=paper.arxiv_id if paper else None,
    )
    book = {
        "title": book_title,
        "source_path": str(pdf_path),
        "sha256": sha256 or None,
        "chunks": len(written),
        "type": "paper" if paper else "book",
        "source_id": source_id,
    }
    if paper is not None:
        book |= {
            "arxiv_id": paper.arxiv_id,
            "version": paper.version,
            "published_at": paper.published_at.isoformat(),
        }
    stage("finalize")
    record_book(client, target, book)
    if collection is None:
        mirror_build(client, settings, target)  # a full build mirrors itself when it ends

    elapsed = time.perf_counter() - start
    logger.info(
        "Ingest complete: book='%s' build='%s' chunks=%d skipped=%d elapsed_s=%.1f",
        book_title,
        target,
        len(chunks),
        skipped,
        elapsed,
    )
    return {
        "book_title": book_title,
        "chunks_indexed": len(chunks),
        "chunks_skipped_duplicate": skipped,
        "elapsed_seconds": elapsed,
        "status": "ok",
        "collection": target,
        "source_id": source_id,
        "sha256": sha256 or None,
        "references": parsed.references,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> None:
    if sys.argv[1:2] == ["arxiv"]:
        from pipeline.papers import cli as arxiv_cli  # the arXiv subcommand

        sys.exit(arxiv_cli(sys.argv[2:]))
    parser = argparse.ArgumentParser(
        description="Ingest PDF books into the RAG vector store. "
        "For arXiv papers: python -m pipeline.ingest arxiv --help"
    )
    parser.add_argument("--path", required=True, help="PDF file or folder of PDFs.")
    parser.add_argument("--title", help="Book title (required for a single file).")
    args = parser.parse_args()

    input_path = Path(args.path)
    if input_path.is_file():
        if not args.title:
            parser.error("--title is required when --path points to a single file.")
        results = [ingest_book(input_path, args.title)]
    elif input_path.is_dir():
        pdfs = sorted(input_path.glob("*.pdf"))
        if not pdfs:
            logger.error("No PDF files found in '%s'.", input_path)
            sys.exit(1)
        results = []
        for pdf in pdfs:
            title = pdf.stem.replace("_", " ").replace("-", " ").title()
            try:
                results.append(ingest_book(pdf, title))
            except Exception as exc:
                logger.error("Failed to ingest '%s': %s", pdf.name, exc, exc_info=True)
                results.append(
                    {
                        "book_title": title,
                        "chunks_indexed": 0,
                        "chunks_skipped_duplicate": 0,
                        "elapsed_seconds": 0.0,
                        "status": "error",
                        "detail": str(exc),
                    }
                )
    else:
        parser.error(f"--path does not exist: {input_path}")

    print("\n=== Ingest Summary ===")
    total_chunks = 0
    for r in results:
        status = r.get("status", "?").upper()
        n = r.get("chunks_indexed", 0)
        total_chunks += n
        print(
            f"  {status:5s}  {r['book_title'][:50]:50s}"
            f"  chunks={n}  skipped={r.get('chunks_skipped_duplicate', 0)}"
            f"  time={r.get('elapsed_seconds', 0):.1f}s"
        )
    print(f"\nTotal: {len(results)} book(s), {total_chunks} chunk(s) indexed.")


if __name__ == "__main__":
    _cli()
