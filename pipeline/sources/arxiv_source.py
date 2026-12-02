"""arXiv papers: metadata from the arXiv API, the PDF for papers added to the library.

Two tiers (docs/adr/0006-arxiv-papers-as-a-second-source.md):
- Metadata and abstract for every paper fetched, by id or by category/query and
  a submission-date window. Cheap: one request returns up to ARXIV_PAGE_SIZE papers.
- The PDF only for a paper added to the library, plus its license, which the
  search API does not return (one OAI-PMH request per paper).

arXiv's API terms ask for at most one request every 3 seconds on a single
connection. Every request here, PDFs included, goes through one Throttle, and
429/503 answers are retried after the delay the server asks for.
"""

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from app.config import Settings, get_logger
from rag_core.papers import InvalidArxivIdError, PaperMetadata, parse_arxiv_id

logger = get_logger(__name__)

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
_OAI_ARXIV = "{http://arxiv.org/OAI/arXiv/}"

_USER_AGENT = "personal-rag-system/0.1 (arXiv API client; 1 request per 3 s)"
_ID_BATCH = 100  # ids per id_list request
_MAX_ATTEMPTS = 4
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_PDF_MAGIC = b"%PDF-"


class ArxivError(RuntimeError):
    """arXiv refused a request, or answered with something unusable."""


class Throttle:
    """Space calls at least *interval* seconds apart (start to start)."""

    def __init__(
        self,
        interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self._interval - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


def _text(element: ET.Element | None) -> str:
    """The element's text with whitespace collapsed (titles and abstracts wrap lines)."""
    return " ".join((element.text or "").split()) if element is not None else ""


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _entry(entry: ET.Element) -> PaperMetadata:
    """One Atom <entry> as a PaperMetadata.

    Raises:
        ArxivError: for arXiv's error entries, or an entry without a usable id.
    """
    raw_id = _text(entry.find(f"{_ATOM}id"))
    if "/api/errors" in raw_id:
        raise ArxivError(f"arXiv: {_text(entry.find(f'{_ATOM}summary')) or raw_id}")
    try:
        arxiv_id, version = parse_arxiv_id(raw_id.split("/abs/", 1)[-1])
    except InvalidArxivIdError as exc:
        raise ArxivError(f"Unexpected arXiv entry id {raw_id!r}") from exc
    primary = entry.find(f"{_ARXIV}primary_category")
    categories = [primary.get("term", "")] if primary is not None else []
    categories += [
        term
        for c in entry.findall(f"{_ATOM}category")
        if (term := c.get("term", "")) and term not in categories
    ]
    published = _text(entry.find(f"{_ATOM}published"))
    updated = _text(entry.find(f"{_ATOM}updated"))
    return PaperMetadata(
        arxiv_id=arxiv_id,
        version=version or 1,
        title=_text(entry.find(f"{_ATOM}title")),
        authors=[_text(a.find(f"{_ATOM}name")) for a in entry.findall(f"{_ATOM}author")],
        abstract=_text(entry.find(f"{_ATOM}summary")),
        categories=[c for c in categories if c],
        published_at=_timestamp(published),
        updated_at=_timestamp(updated) if updated else None,
        doi=_text(entry.find(f"{_ARXIV}doi")) or None,
        comment=_text(entry.find(f"{_ARXIV}comment")) or None,
        journal_ref=_text(entry.find(f"{_ARXIV}journal_ref")) or None,
    )


def parse_feed(xml: bytes) -> tuple[list[PaperMetadata], int]:
    """(papers, total results of the query) from an arXiv API Atom feed.

    Raises:
        ArxivError: if the feed is not XML, or holds arXiv's error entry.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivError(f"arXiv returned a malformed feed: {exc}") from exc
    total = int(_text(root.find(f"{_OPENSEARCH}totalResults")) or 0)
    return [_entry(e) for e in root.findall(f"{_ATOM}entry")], total


def parse_license(xml: bytes) -> str | None:
    """The license URL in an OAI-PMH GetRecord (arXiv format) response, if any."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    return _text(root.find(f".//{_OAI_ARXIV}license")) or None


def search_query(*, category: str | None, query: str | None, since: date, until: date) -> str:
    """arXiv search_query for a category and/or a query, submitted in [since, until].

    *query* uses arXiv's own syntax, e.g. 'abs:"retrieval augmented"'.
    """
    if not category and not query:
        raise ValueError("Give a category, a query, or both.")
    if since > until:
        raise ValueError(f"since ({since}) is after until ({until})")
    parts = []
    if category:
        if not re.fullmatch(r"[a-z-]+(\.[A-Za-z-]+)?", category):
            raise ValueError(f"Not an arXiv category: {category!r} (e.g. cs.LG)")
        parts.append(f"cat:{category}")
    if query:
        parts.append(f"({query})")
    parts.append(f"submittedDate:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]")
    return " AND ".join(parts)


class ArxivClient:
    """The arXiv API, one throttled request at a time."""

    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        throttle: Throttle | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._http = http or httpx.Client(
            timeout=settings.arxiv_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        )
        self._throttle = throttle or Throttle(settings.arxiv_request_interval_seconds)
        self._sleep = sleep

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ArxivClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- requests -------------------------------------------------------------------

    def _get(self, url: str, params: dict | None = None, *, stream: bool = False) -> httpx.Response:
        """GET through the throttle, retrying 429/5xx and dropped connections.

        Raises:
            ArxivError: on another error status, or when retries run out.
        """
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._throttle.wait()
            try:
                request = self._http.build_request("GET", url, params=params)
                response = self._http.send(request, stream=stream)
            except httpx.TransportError as exc:
                if attempt == _MAX_ATTEMPTS:
                    raise ArxivError(f"arXiv unreachable: {exc}") from exc
                self._sleep(10.0 * attempt)
                continue
            if response.status_code in _RETRY_STATUSES and attempt < _MAX_ATTEMPTS:
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 10.0 * attempt
                response.close()
                logger.warning(
                    "arXiv answered %d; retrying in %.0f s.", response.status_code, delay
                )
                self._sleep(delay)
                continue
            if response.status_code >= 400:
                if stream:
                    response.read()
                detail = response.text[:300]
                response.close()
                raise ArxivError(f"arXiv answered {response.status_code} for {url}: {detail}")
            return response
        raise ArxivError(f"arXiv kept failing for {url}")  # pragma: no cover

    def _feed(self, params: dict) -> tuple[list[PaperMetadata], int]:
        response = self._get(self._settings.arxiv_api_url, params)
        return parse_feed(response.content)

    # -- tier 1: metadata -----------------------------------------------------------

    def fetch(self, ids: list[str]) -> list[PaperMetadata]:
        """Metadata of *ids*: the version named, else the latest.

        Raises:
            InvalidArxivIdError: if an id is malformed.
            ArxivError: if arXiv fails, or does not know an id.
        """
        wanted = []
        for raw in ids:
            arxiv_id, version = parse_arxiv_id(raw)
            wanted.append(f"{arxiv_id}v{version}" if version else arxiv_id)
        papers: list[PaperMetadata] = []
        for start in range(0, len(wanted), _ID_BATCH):
            batch = wanted[start : start + _ID_BATCH]
            found, _ = self._feed(
                {"id_list": ",".join(batch), "start": 0, "max_results": len(batch)}
            )
            papers += found
        known = {p.arxiv_id for p in papers}
        missing = [i for i in wanted if parse_arxiv_id(i)[0] not in known]
        if missing:
            raise ArxivError(f"arXiv has no paper {', '.join(missing)}")
        return papers

    def search(
        self,
        *,
        category: str | None = None,
        query: str | None = None,
        since: date,
        until: date | None = None,
        limit: int | None = None,
    ) -> Iterator[PaperMetadata]:
        """Papers in *category* and/or matching *query*, submitted in [since, until], newest first.

        Pages through every result (one throttled request per ARXIV_PAGE_SIZE) up to *limit*.

        Raises:
            ValueError: for a bad category or window.
            ArxivError: if arXiv fails.
        """
        until = until or datetime.now(timezone.utc).date()
        params = {
            "search_query": search_query(category=category, query=query, since=since, until=until),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        page_size = self._settings.arxiv_page_size
        start, yielded = 0, 0
        while True:
            papers, total = self._feed({**params, "start": start, "max_results": page_size})
            for paper in papers:
                yield paper
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            start += page_size
            # An empty page before the end is an arXiv hiccup; stopping keeps the sync idempotent.
            if not papers or start >= total:
                logger.info("arXiv search '%s': %d of %d.", params["search_query"], yielded, total)
                return

    # -- tier 2: library papers -----------------------------------------------------

    def fetch_license(self, arxiv_id: str) -> str | None:
        """The paper's license URL (from OAI-PMH), or None when arXiv records none."""
        response = self._get(
            self._settings.arxiv_oai_url,
            {
                "verb": "GetRecord",
                "identifier": f"oai:arXiv.org:{arxiv_id}",
                "metadataPrefix": "arXiv",
            },
        )
        return parse_license(response.content)

    def download_pdf(self, paper: PaperMetadata, directory: Path, max_bytes: int) -> Path:
        """Save the paper's PDF as <directory>/<id>v<N>.pdf (kept if already there).

        Raises:
            ArxivError: if the download fails, is not a PDF, or exceeds *max_bytes*.
        """
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{paper.file_stem}.pdf"
        if target.is_file() and target.read_bytes()[:5] == _PDF_MAGIC:
            return target
        partial = target.with_suffix(".pdf.part")
        response = self._get(paper.pdf_url, stream=True)
        size = 0
        head = b""
        try:
            with partial.open("wb") as handle:
                for block in response.iter_bytes():
                    size += len(block)
                    if size > max_bytes:
                        raise ArxivError(f"{paper.pdf_url} is larger than {max_bytes} bytes")
                    if len(head) < len(_PDF_MAGIC):
                        head += block[: len(_PDF_MAGIC) - len(head)]
                    handle.write(block)
            if head != _PDF_MAGIC:
                raise ArxivError(f"{paper.pdf_url} did not return a PDF")
        except BaseException:
            partial.unlink(missing_ok=True)  # closed by now (Windows cannot delete open files)
            raise
        finally:
            response.close()
        partial.replace(target)
        logger.info("Downloaded %s (%.1f MB).", target.name, size / 1e6)
        return target


def metadata_path(pdf_path: Path) -> Path:
    """Where a library paper's metadata is kept: next to its PDF."""
    return pdf_path.with_suffix(".json")


def write_metadata(pdf_path: Path, paper: PaperMetadata) -> Path:
    path = metadata_path(pdf_path)
    path.write_text(paper.model_dump_json(indent=2), encoding="utf-8")
    return path


def read_metadata(pdf_path: Path) -> PaperMetadata | None:
    """The metadata saved next to *pdf_path*, or None if there is none."""
    path = metadata_path(pdf_path)
    if not path.is_file():
        return None
    return PaperMetadata.model_validate_json(path.read_text(encoding="utf-8"))
