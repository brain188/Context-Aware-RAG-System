"""A cited page as a PNG: rendered from the indexed PDF on demand, then cached on disk.

The client names a document by its source_id (a citation's `source_id`), or by
a cited chunk (its `chunk_id`), and a page number; it never names a file. The
file is looked up in the record of the index build that serves queries: every
ingest writes the document's path and sha256 there (pipeline/index_registry.py).
A chunk leads to its document through its own payload: its source_id, or for
chunks indexed before contract v2 its source_path, which must be in the record. The file is used only while its
sha256 still matches, so a replaced or edited PDF never shows pages that the
citations were not cut from.

A source_id names one version of one document ("book:<sha256 prefix>",
"arxiv:<id>v<N>"), so a rendered page never changes: images are cached on disk
(PAGE_CACHE_DIR, oldest deleted past PAGE_CACHE_MAX_MB) and served as immutable.

With a chunk id, the cited chunk's lines are highlighted on the page. Lines
that cannot be found (text the preprocessor rejoined, say) are skipped; the
page itself is shown regardless.

TASKLIST 1.8 puts the renderer in pipeline/; it lives here because the API
never imports pipeline/ (docs/adr/0005).
"""

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import Settings, get_logger
from app.errors import NotFoundError
from app.models import ChunkSource
from app.retrieval.errors import VectorStoreError
from app.services.index_version import BUILD_DOCUMENTS_KEY, resolve_collection
from app.services.library import LibraryCatalog

logger = get_logger(__name__)

SOURCE_ID_PATTERN = r"^(book|arxiv):[A-Za-z0-9._/-]{1,80}$"
_RECORD_TTL_SECONDS = 60.0
# Shorter lines (a single term, a formula fragment) also match running heads and margins.
_MIN_HIGHLIGHT_CHARS = 25
_MIN_HIGHLIGHT_WORDS = 3
_SEARCH_CHARS = 80  # search for the start of each line; long lines rarely match whole
_HIGHLIGHT_COLOR = (1.0, 0.85, 0.0)


@dataclass(frozen=True)
class SourceFile:
    """An indexed document's file, as the build record has it."""

    source_id: str
    title: str
    path: Path
    sha256: str | None


def source_id_of(entry: dict[str, Any]) -> str | None:
    """A record entry's source_id; derived from the file hash for books indexed before v2."""
    if entry.get("source_id"):
        return str(entry["source_id"])
    sha = entry.get("sha256")
    return f"book:{str(sha)[:16]}" if sha and entry.get("type") != "paper" else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def highlight_lines(text: str) -> list[str]:
    """The pieces of a chunk to look for on its page: the start of each long-enough line."""
    pieces = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if len(line) >= _MIN_HIGHLIGHT_CHARS and len(line.split()) >= _MIN_HIGHLIGHT_WORDS:
            pieces.append(line[:_SEARCH_CHARS])
    return pieces


def render_page_png(path: Path, page: int, dpi: int, highlights: list[str]) -> bytes:
    """PNG bytes of *page* (1-based) of the PDF at *path*, with *highlights* marked.

    Raises:
        NotFoundError: if the page does not exist.
    """
    with fitz.open(path) as doc:
        if not 1 <= page <= doc.page_count:
            raise NotFoundError(f"Page {page} is not in this document (1-{doc.page_count}).")
        pdf_page = doc[page - 1]
        for piece in highlights:
            for quad in pdf_page.search_for(piece, quads=True):
                annot = pdf_page.add_highlight_annot(quad)
                annot.set_colors(stroke=_HIGHLIGHT_COLOR)
                annot.update()
        # The annotations live in memory only: the file is never saved.
        return pdf_page.get_pixmap(dpi=dpi, annots=True).tobytes("png")


class PageRenderer:
    """Resolve source ids through the serving build's record; render and cache pages."""

    def __init__(
        self,
        qdrant: AsyncQdrantClient,
        catalog: LibraryCatalog,
        settings: Settings,
        clock: Any = time.monotonic,
    ) -> None:
        self._qdrant = qdrant
        self._catalog = catalog
        self._alias = settings.qdrant_collection
        self._cache_dir = settings.page_cache_dir
        self._cache_bytes = settings.page_cache_max_mb * 1024 * 1024
        self._clock = clock
        self._sources: dict[str, SourceFile] = {}
        self._loaded_at: float | None = None
        self._verified: dict[tuple[Path, int, int], bool] = {}  # (path, size, mtime) -> ok
        self._lock = asyncio.Lock()
        self._renders = asyncio.Semaphore(2)  # rendering is CPU work in the thread pool

    async def render(
        self, source_id: str | None, page: int, dpi: int, chunk_id: str | None = None
    ) -> bytes:
        """The PNG of *page* of the document *source_id*, or of *chunk_id*'s document.

        With *chunk_id*, that chunk's lines are highlighted when it is on this page.

        Raises:
            NotFoundError: unknown source or chunk, file missing or changed, or no such page.
            VectorStoreError: if the build record or the chunk cannot be read.
        """
        chunk = await self._chunk(chunk_id) if chunk_id is not None else None
        if source_id is not None:
            source = await self._source(source_id)
        elif chunk is not None:
            source = await self._source_of(chunk)
        else:
            raise NotFoundError("Name a source_id, or the chunk_id of an indexed chunk.")
        highlights = self._highlights(chunk, source, page) if chunk is not None else []
        mark = chunk_id if highlights else None
        cached = self._cache_path(source.source_id, page, dpi, mark)
        if cached.is_file():
            return cached.read_bytes()
        loop = asyncio.get_running_loop()
        async with self._renders:
            await loop.run_in_executor(None, self._check_file, source)
            png = await loop.run_in_executor(
                None, render_page_png, source.path, page, dpi, highlights
            )
            await loop.run_in_executor(None, self._store, cached, png)
        return png

    # -- resolving ------------------------------------------------------------------

    async def _source(self, source_id: str) -> SourceFile:
        await self._fresh_record(lambda: source_id in self._sources)
        source = self._sources.get(source_id)
        if source is None:
            raise NotFoundError(f"No indexed document with source_id '{source_id}'.")
        return source

    async def _source_of(self, chunk: ChunkSource) -> SourceFile:
        """The document a chunk was cut from: by its source_id, else by its file (v1)."""
        meta = chunk.metadata
        if meta.source_id:
            return await self._source(meta.source_id)
        path = Path(meta.source_path)
        await self._fresh_record(lambda: any(s.path == path for s in self._sources.values()))
        source = next((s for s in self._sources.values() if s.path == path), None)
        if source is None:
            raise NotFoundError(
                f"The document of chunk {chunk.chunk_id} is not in the index record."
            )
        return source

    async def _fresh_record(self, found: Any) -> None:
        """Reload the record when it is old, or when *found()* says it lacks what we need."""
        async with self._lock:
            stale = self._loaded_at is None or (
                self._clock() - self._loaded_at > _RECORD_TTL_SECONDS
            )
            if stale or not found():
                await self._load_record()

    async def _load_record(self) -> None:
        try:
            build = await resolve_collection(self._qdrant, self._alias)
            info = await self._qdrant.get_collection(build)
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            raise VectorStoreError(f"Could not read the index build record: {exc}") from exc
        sources: dict[str, SourceFile] = {}
        for entry in (info.config.metadata or {}).get(BUILD_DOCUMENTS_KEY, []):
            source_id = source_id_of(entry)
            if source_id and entry.get("source_path"):
                sources[source_id] = SourceFile(
                    source_id=source_id,
                    title=str(entry.get("title", "")),
                    path=Path(str(entry["source_path"])),
                    sha256=entry.get("sha256"),
                )
        self._sources = sources
        self._loaded_at = self._clock()

    def _check_file(self, source: SourceFile) -> None:
        """The file must exist, be a PDF, and still be the one that was indexed."""
        path = source.path
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise NotFoundError(f"The PDF of '{source.title}' is not on this machine ({path}).")
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns)
        if key not in self._verified:
            self._verified[key] = source.sha256 is None or _file_sha256(path) == source.sha256
        if not self._verified[key]:
            raise NotFoundError(
                f"The PDF of '{source.title}' changed since it was indexed; re-ingest it to "
                "see its pages."
            )

    async def _chunk(self, chunk_id: str) -> ChunkSource | None:
        try:
            return await self._catalog.chunk(chunk_id)
        except ValueError as exc:  # not a UUID
            raise NotFoundError(f"No chunk {chunk_id}") from exc

    @staticmethod
    def _highlights(chunk: ChunkSource, source: SourceFile, page: int) -> list[str]:
        """Lines of the cited chunk to mark, if it belongs to this document and page."""
        meta = chunk.metadata
        same_document = (
            meta.source_id == source.source_id
            if meta.source_id
            else Path(meta.source_path) == source.path
        )
        if not same_document or not meta.page_start <= page <= meta.page_end:
            return []
        return highlight_lines(chunk.text)

    # -- the disk cache --------------------------------------------------------------

    def _cache_path(self, source_id: str, page: int, dpi: int, chunk_id: str | None) -> Path:
        key = hashlib.sha256(source_id.encode()).hexdigest()[:24]
        mark = f"-h{re.sub(r'[^0-9a-f]', '', chunk_id)[:32]}" if chunk_id else ""
        return self._cache_dir / key / f"p{page}-d{dpi}{mark}.png"

    def _store(self, path: Path, png: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(png)
        partial.replace(path)
        self._evict()

    def _evict(self) -> None:
        """Delete the oldest images until the cache is under 90% of its limit."""
        files = [(f.stat(), f) for f in self._cache_dir.rglob("*.png")]
        total = sum(st.st_size for st, _ in files)
        if total <= self._cache_bytes:
            return
        for st, file in sorted(files, key=lambda item: item[0].st_mtime_ns):
            if total <= self._cache_bytes * 0.9:
                break
            file.unlink(missing_ok=True)
            total -= st.st_size
