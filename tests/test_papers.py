"""arXiv papers as a second source (TASKLIST 1.6).

Covers the arXiv client (feeds, paging, throttling, retries, downloads), the
paper structure parser (numbered sections, abstract, references cut out),
contract v2 on chunks, paper filters and "latest N papers" on local Qdrant,
paper citations, re-ingest of a new version, the registry rebuilding papers,
the `papers` catalog, and the add/sync orchestration. arXiv itself is never
called: httpx runs on a MockTransport, and the orchestration gets a fake client.
"""

import asyncio
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient, QdrantClient

from app.config import Settings
from app.db.repositories import PaperRepository
from app.models import Chunk, ChunkMetadata, QueryRequest, RetrievalFilter, ScoredChunk
from app.retrieval.filters import filter_from_request, to_qdrant_filter
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.sparse_encoder import BM25SparseEncoder
from app.services.citation import citation_label, finalize_citations, format_sources
from conftest import FakeEmbedder, make_settings, metadata_store
from pipeline.chunker import link_neighbours, stamp_source
from pipeline.extractors.pdf_extractor import DocumentPage, ExtractedDocument, LineInfo, TocEntry
from pipeline.extractors.structure_parser import (
    cited_arxiv_ids,
    parse_paper_structure,
    parse_references,
)
from pipeline.index_registry import BookSource, RegistryError, build, get_build, record_book
from pipeline.papers import (
    PapersError,
    add_to_library,
    build_parser,
    cli,
    default_since,
    sync_catalog,
)
from pipeline.sources.arxiv_source import (
    ArxivClient,
    ArxivError,
    Throttle,
    parse_feed,
    parse_license,
    read_metadata,
    search_query,
    write_metadata,
)
from pipeline.vector_store import (
    collection_schema,
    delete_book_chunks,
    ensure_collection,
    upsert_chunks,
)
from rag_core.chunk import CHUNK_SCHEMA_VERSION
from rag_core.papers import InvalidArxivIdError, PaperMetadata, parse_arxiv_id

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>{total}</opensearch:totalResults>
  {entries}
</feed>"""

ENTRY = """<entry>
    <id>http://arxiv.org/abs/{id}</id>
    <title>{title}</title>
    <updated>2023-08-02T00:41:18Z</updated>
    <summary>  The dominant sequence
      transduction models.  </summary>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <published>2017-06-12T17:57:34Z</published>
    <arxiv:comment>15 pages</arxiv:comment>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
    <arxiv:primary_category term="cs.CL"/>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
  </entry>"""


def _feed(*ids: str, total: int | None = None) -> bytes:
    entries = "".join(ENTRY.format(id=i, title=f"Paper\n   {i}") for i in ids)
    count = len(ids) if total is None else total
    return ATOM.format(total=count, entries=entries).encode()


def _paper(arxiv_id: str = "1706.03762", version: int = 7, **fields) -> PaperMetadata:
    values = {
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer"],
        "abstract": "We propose the Transformer.",
        "categories": ["cs.CL", "cs.LG"],
        "published_at": datetime(2017, 6, 12, 17, 57, tzinfo=timezone.utc),
        "license": "http://arxiv.org/licenses/nonexclusive-distrib/1.0/",
    }
    return PaperMetadata(arxiv_id=arxiv_id, version=version, **{**values, **fields})


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(
        tmp_path,
        arxiv_papers_dir=tmp_path / "papers",
        arxiv_page_size=2,
        arxiv_request_interval_seconds=0.0,
    )


class Recorder:
    """A MockTransport handler that answers from a queue and records each request."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)


def _client(settings: Settings, recorder: Recorder, sleeps: list[float]) -> ArxivClient:
    http = httpx.Client(transport=httpx.MockTransport(recorder))
    return ArxivClient(settings, http=http, sleep=sleeps.append)


# ---------------------------------------------------------------------------
# arXiv ids and feeds
# ---------------------------------------------------------------------------


class TestArxivIds:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1706.03762", ("1706.03762", None)),
            ("1706.03762v7", ("1706.03762", 7)),
            ("arXiv:2401.12345v2", ("2401.12345", 2)),
            ("https://arxiv.org/abs/2401.12345v2", ("2401.12345", 2)),
            ("https://arxiv.org/pdf/2401.12345.pdf", ("2401.12345", None)),
            ("hep-th/9901001v1", ("hep-th/9901001", 1)),
        ],
    )
    def test_parses_every_spelling(self, text: str, expected: tuple) -> None:
        assert parse_arxiv_id(text) == expected

    @pytest.mark.parametrize("text", ["", "1706", "attention.pdf", "1706.03762v"])
    def test_rejects_what_is_not_an_id(self, text: str) -> None:
        with pytest.raises(InvalidArxivIdError):
            parse_arxiv_id(text)

    def test_paper_ids_and_urls(self) -> None:
        paper = _paper()
        assert paper.source_id == "arxiv:1706.03762v7"
        assert paper.pdf_url == "https://arxiv.org/pdf/1706.03762v7"
        assert _paper("hep-th/9901001", 1).file_stem == "hep-th_9901001v1"


class TestFeedParsing:
    def test_reads_every_field(self) -> None:
        papers, total = parse_feed(_feed("1706.03762v7", "hep-th/9901001v2"))
        assert total == 2
        first, old_style = papers
        assert (first.arxiv_id, first.version) == ("1706.03762", 7)
        assert first.title == "Paper 1706.03762v7"  # whitespace collapsed
        assert first.abstract == "The dominant sequence transduction models."
        assert first.authors == ["Ashish Vaswani", "Noam Shazeer"]
        assert first.categories == ["cs.CL", "cs.LG"]  # primary first, no repeats
        assert first.published_at == datetime(2017, 6, 12, 17, 57, 34, tzinfo=timezone.utc)
        assert (first.doi, first.comment, first.license) == ("10.1000/xyz", "15 pages", None)
        assert (old_style.arxiv_id, old_style.version) == ("hep-th/9901001", 2)

    def test_an_error_entry_raises(self) -> None:
        xml = ATOM.format(
            total=1,
            entries="<entry><id>http://arxiv.org/api/errors#bad_id</id>"
            "<summary>incorrect id format for 17</summary></entry>",
        ).encode()
        with pytest.raises(ArxivError, match="incorrect id format"):
            parse_feed(xml)

    def test_malformed_xml_raises(self) -> None:
        with pytest.raises(ArxivError):
            parse_feed(b"<feed")

    def test_license_from_oai(self) -> None:
        xml = (
            b'<OAI-PMH><GetRecord><record><metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">'
            b"<license>http://creativecommons.org/licenses/by/4.0/</license>"
            b"</arXiv></metadata></record></GetRecord></OAI-PMH>"
        )
        assert parse_license(xml) == "http://creativecommons.org/licenses/by/4.0/"
        assert parse_license(b"<OAI-PMH/>") is None


class TestSearchQuery:
    def test_category_query_and_window(self) -> None:
        q = search_query(
            category="cs.LG", query='abs:"rag"', since=date(2026, 11, 28), until=date(2026, 12, 1)
        )
        assert q == 'cat:cs.LG AND (abs:"rag") AND submittedDate:[202611280000 TO 202612012359]'

    def test_needs_a_category_or_a_query(self) -> None:
        with pytest.raises(ValueError):
            search_query(category=None, query=None, since=date(2026, 1, 1), until=date(2026, 1, 2))

    def test_rejects_a_bad_category_and_an_inverted_window(self) -> None:
        with pytest.raises(ValueError):
            search_query(
                category="cs LG", query=None, since=date(2026, 1, 1), until=date(2026, 1, 2)
            )
        with pytest.raises(ValueError):
            search_query(
                category="cs.LG", query=None, since=date(2026, 1, 2), until=date(2026, 1, 1)
            )


# ---------------------------------------------------------------------------
# The client: throttling, paging, retries, downloads
# ---------------------------------------------------------------------------


class TestThrottle:
    def test_spaces_calls_apart(self) -> None:
        now = [100.0]
        sleeps: list[float] = []
        throttle = Throttle(3.0, clock=lambda: now[0], sleep=sleeps.append)
        throttle.wait()  # first call: no wait
        now[0] += 1.0
        throttle.wait()
        now[0] += 5.0
        throttle.wait()  # already 5 s later
        assert sleeps == [2.0]


class TestArxivClient:
    def test_every_request_goes_through_the_throttle(self, settings: Settings) -> None:
        waits: list[int] = []

        class CountingThrottle(Throttle):
            def wait(self) -> None:
                waits.append(1)

        recorder = Recorder(httpx.Response(200, content=_feed("1706.03762v7")))
        http = httpx.Client(transport=httpx.MockTransport(recorder))
        client = ArxivClient(settings, http=http, throttle=CountingThrottle(3.0))
        client.fetch(["1706.03762"])
        assert len(waits) == len(recorder.requests) == 1

    def test_fetch_names_the_versions_asked_for(self, settings: Settings) -> None:
        recorder = Recorder(httpx.Response(200, content=_feed("1706.03762v5", "2005.11401v4")))
        papers = _client(settings, recorder, []).fetch(["1706.03762v5", "arXiv:2005.11401"])
        assert [p.versioned_id for p in papers] == ["1706.03762v5", "2005.11401v4"]
        assert recorder.requests[0].url.params["id_list"] == "1706.03762v5,2005.11401"

    def test_fetch_fails_for_an_unknown_id(self, settings: Settings) -> None:
        recorder = Recorder(httpx.Response(200, content=_feed()))
        with pytest.raises(ArxivError, match="no paper 9999.99999"):
            _client(settings, recorder, []).fetch(["9999.99999"])

    def test_search_pages_until_the_total(self, settings: Settings) -> None:
        recorder = Recorder(
            httpx.Response(200, content=_feed("2611.00001v1", "2611.00002v1", total=3)),
            httpx.Response(200, content=_feed("2611.00003v1", total=3)),
        )
        papers = list(
            _client(settings, recorder, []).search(category="cs.LG", since=date(2026, 11, 1))
        )
        assert [p.arxiv_id for p in papers] == ["2611.00001", "2611.00002", "2611.00003"]
        starts = [r.url.params["start"] for r in recorder.requests]
        assert starts == ["0", "2"]
        assert recorder.requests[0].url.params["sortBy"] == "submittedDate"

    def test_search_stops_at_the_limit(self, settings: Settings) -> None:
        recorder = Recorder(
            httpx.Response(200, content=_feed("2611.00001v1", "2611.00002v1", total=9))
        )
        client = _client(settings, recorder, [])
        papers = list(client.search(category="cs.LG", since=date(2026, 11, 1), limit=1))
        assert len(papers) == 1 and len(recorder.requests) == 1

    def test_retries_after_the_delay_arxiv_asks_for(self, settings: Settings) -> None:
        sleeps: list[float] = []
        recorder = Recorder(
            httpx.Response(503, headers={"Retry-After": "7"}),
            httpx.Response(200, content=_feed("1706.03762v7")),
        )
        assert _client(settings, recorder, sleeps).fetch(["1706.03762"])
        assert sleeps == [7.0]

    def test_a_client_error_is_not_retried(self, settings: Settings) -> None:
        recorder = Recorder(httpx.Response(400, text="bad query"))
        with pytest.raises(ArxivError, match="400"):
            _client(settings, recorder, []).fetch(["1706.03762"])
        assert len(recorder.requests) == 1

    def test_downloads_a_pdf_once(self, settings: Settings, tmp_path: Path) -> None:
        recorder = Recorder(httpx.Response(200, content=b"%PDF-1.5 body"))
        client = _client(settings, recorder, [])
        path = client.download_pdf(_paper(), tmp_path / "papers", max_bytes=1000)
        assert path.name == "1706.03762v7.pdf" and path.read_bytes() == b"%PDF-1.5 body"
        assert client.download_pdf(_paper(), tmp_path / "papers", max_bytes=1000) == path
        assert len(recorder.requests) == 1  # the second call found the file

    def test_refuses_what_is_not_a_pdf_or_too_large(
        self, settings: Settings, tmp_path: Path
    ) -> None:
        recorder = Recorder(
            httpx.Response(200, content=b"<html>captcha</html>"),
            httpx.Response(200, content=b"%PDF-" + b"x" * 100),
        )
        client = _client(settings, recorder, [])
        with pytest.raises(ArxivError, match="did not return a PDF"):
            client.download_pdf(_paper(), tmp_path, max_bytes=1000)
        with pytest.raises(ArxivError, match="larger than"):
            client.download_pdf(_paper(), tmp_path, max_bytes=50)
        assert not list(tmp_path.glob("*.pdf"))

    def test_metadata_sits_next_to_the_pdf(self, tmp_path: Path) -> None:
        pdf = tmp_path / "1706.03762v7.pdf"
        assert read_metadata(pdf) is None
        write_metadata(pdf, _paper())
        assert read_metadata(pdf) == _paper()


# ---------------------------------------------------------------------------
# Paper structure
# ---------------------------------------------------------------------------

BODY = 10.0


def _line(text: str, size: float = BODY, bold: bool = False, start: bool = True) -> LineInfo:
    return LineInfo(text=text, font_size=size, is_bold=bold, block_start=start)


def _doc(pages: list[list[LineInfo]], toc: tuple = ()) -> ExtractedDocument:
    return ExtractedDocument(
        source_path="/papers/1706.03762v7.pdf",
        title="1706.03762v7",
        pages=[
            DocumentPage(page_number=n, text="", lines=lines)
            for n, lines in enumerate(pages, start=1)
        ],
        body_font_size=BODY,
        toc=[TocEntry(level=lv, title=t, page=p) for lv, t, p in toc],
    )


def _paper_pages() -> list[list[LineInfo]]:
    """Title page, two numbered sections (one with a subsection), references, an appendix.

    Section numbers are printed on their own line above the title, as LaTeX does,
    and "Attention" is first printed as a figure label.
    """
    return [
        [
            _line("Attention Is All You Need", size=17, bold=True),
            _line("Ashish Vaswani  avaswani@google.com"),
            _line("Abstract", size=12, bold=True),
            _line("The dominant models are recurrent."),
            _line("1", size=12, bold=True),
            _line("Introduction", size=12, bold=True, start=False),
            _line("Recurrent networks are the state of the art [1]."),
        ],
        [
            _line("Attention", start=True),  # a figure label, before the real heading
            _line("Figure 1: the model."),
            _line("2", size=12, bold=True),
            _line("Attention", size=12, bold=True, start=False),
            _line("An attention function maps a query to an output."),
            _line("2.1", bold=True),
            _line("Scaled Dot-Product Attention", bold=True, start=False),
            _line("We divide by the square root of the key size."),
            _line("References", size=12, bold=True),
            _line("[1] Jimmy Ba. Layer normalization. arXiv preprint arXiv:1607.06450, 2016."),
            _line("[2] Dzmitry Bahdanau. Neural machine translation by jointly learning"),
            _line("to align. CoRR, abs/1409.0473, 2014.", start=False),
            _line("[3] Sepp Hochreiter. Long short-term memory. 1997."),
            _line("2"),  # page number
        ],
        [
            _line("A Proofs", size=12, bold=True),
            _line("The proof follows from the definitions."),
        ],
    ]


TOC = (
    (1, "Introduction", 1),
    (1, "Attention", 2),
    (2, "Scaled Dot-Product Attention", 2),
    (1, "A Proofs", 3),
)


class TestPaperStructure:
    def test_sections_carry_their_printed_numbers(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages(), TOC), "Attention", "Abstract text.")
        assert [(s.chapter, s.section) for s in parsed.sections] == [
            ("Abstract", "Abstract"),
            ("1 Introduction", "1 Introduction"),
            ("2 Attention", "2 Attention"),
            ("2 Attention", "2.1 Scaled Dot-Product Attention"),
            ("A Proofs", "A Proofs"),
        ]

    def test_the_abstract_from_arxiv_replaces_the_front_matter(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages(), TOC), "Attention", "Abstract text.")
        abstract = parsed.sections[0]
        assert abstract.text == "Abstract text." and abstract.page_start == 1
        assert not any("avaswani" in s.text for s in parsed.sections)

    def test_without_an_abstract_the_front_matter_is_kept(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages(), TOC), "Attention", None)
        assert parsed.sections[0].section == "Abstract"
        assert "recurrent" in parsed.sections[0].text

    def test_a_figure_label_does_not_start_the_section(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages(), TOC), "Attention", "A.")
        intro = parsed.sections[1]
        assert "Figure 1" in intro.text  # before the real heading, so the previous section's
        assert parsed.sections[2].text.startswith("2\nAttention")

    def test_references_are_cut_out_and_kept(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages(), TOC), "Attention", "A.")
        text = " ".join(s.text for s in parsed.sections)
        assert "Hochreiter" not in text and "References" not in text
        assert parsed.references == [
            "[1] Jimmy Ba. Layer normalization. arXiv preprint arXiv:1607.06450, 2016.",
            "[2] Dzmitry Bahdanau. Neural machine translation by jointly learning to align. "
            "CoRR, abs/1409.0473, 2014.",
            "[3] Sepp Hochreiter. Long short-term memory. 1997.",
        ]
        assert cited_arxiv_ids(parsed.references) == ["1607.06450", "1409.0473"]
        assert "proof follows" in parsed.sections[-1].text  # the appendix is still indexed

    def test_numbered_headings_without_an_outline(self) -> None:
        parsed = parse_paper_structure(_doc(_paper_pages()), "Attention", "A.")
        sections = [s.section for s in parsed.sections]
        assert "1 Introduction" in sections and "2.1 Scaled Dot-Product Attention" in sections
        assert parsed.references and sections[-1] == "A Proofs"

    def test_author_year_references_split_at_paragraphs(self) -> None:
        lines = [
            (5, _line("Ba, J. Layer normalization.")),
            (5, _line("2016.", start=False)),
            (5, _line("Bahdanau, D. Neural machine")),
            (5, _line("translation. 2014.")),  # wraps as its own block: same entry
        ]
        assert parse_references(lines) == [
            "Ba, J. Layer normalization. 2016.",
            "Bahdanau, D. Neural machine translation. 2014.",
        ]


# ---------------------------------------------------------------------------
# Contract v2
# ---------------------------------------------------------------------------


def _meta(**fields) -> ChunkMetadata:
    values = {
        "book": "Attention Is All You Need",
        "chapter": "3 Model Architecture",
        "section": "3.2 Attention",
        "page_start": 4,
        "page_end": 4,
        "source_path": "/papers/1706.03762v7.pdf",
        "content_hash": "h",
    }
    return ChunkMetadata(**{**values, **fields})


class TestContractV2:
    def test_a_v1_payload_still_loads_as_a_book(self) -> None:
        meta = ChunkMetadata.model_validate(
            {
                "book": "PRML",
                "chapter": "1",
                "section": "1.1",
                "page_start": 1,
                "page_end": 2,
                "source_path": "/books/prml.pdf",
                "content_hash": "h",
                "text": "ignored",
            }
        )
        assert (meta.schema_version, meta.source_type, meta.source_id) == (1, "book", None)

    def test_neighbours_are_linked_in_reading_order(self) -> None:
        chunks = [Chunk(text=str(i), metadata=_meta()) for i in range(3)]
        link_neighbours(chunks)
        ids = [c.chunk_id for c in chunks]
        assert [c.metadata.chunk_index for c in chunks] == [0, 1, 2]
        assert [c.metadata.prev_chunk_id for c in chunks] == [None, ids[0], ids[1]]
        assert [c.metadata.next_chunk_id for c in chunks] == [ids[1], ids[2], None]

    def test_paper_fields_are_stamped(self) -> None:
        chunks = [Chunk(text="x", metadata=_meta())]
        paper = _paper()
        stamp_source(chunks, source_id=paper.source_id, index_version="chunks_v2", paper=paper)
        meta = chunks[0].metadata
        assert (meta.source_type, meta.source_id, meta.index_version) == (
            "paper",
            "arxiv:1706.03762v7",
            "chunks_v2",
        )
        assert (meta.arxiv_id, meta.categories) == ("1706.03762", ["cs.CL", "cs.LG"])
        assert meta.published_at == paper.published_at and meta.license == paper.license

    def test_the_schema_version_moved(self) -> None:
        assert CHUNK_SCHEMA_VERSION == 2


# ---------------------------------------------------------------------------
# Filters, latest papers, citations
# ---------------------------------------------------------------------------


def _paper_chunk(arxiv_id: str, published: datetime, text: str, settings: Settings) -> Chunk:
    meta = _meta(
        book=f"Paper {arxiv_id}",
        source_type="paper",
        source_id=f"arxiv:{arxiv_id}v1",
        arxiv_id=arxiv_id,
        published_at=published,
        source_path=f"/papers/{arxiv_id}v1.pdf",
        content_hash=text,
    )
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, text)),
        text=text,
        metadata=meta,
        embedding=FakeEmbedder().embed_query("neural"),
    )


def _book_chunk(text: str) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, text)),
        text=text,
        metadata=_meta(book="PRML", source_path="/books/prml.pdf", content_hash=text),
        embedding=FakeEmbedder().embed_query("neural"),
    )


def _corpus(settings: Settings) -> list[Chunk]:
    return [
        _paper_chunk(
            "2401.00001", datetime(2024, 1, 5, tzinfo=timezone.utc), "old neural", settings
        ),
        _paper_chunk(
            "2611.00001", datetime(2026, 11, 2, tzinfo=timezone.utc), "new neural", settings
        ),
        _paper_chunk(
            "2611.00001", datetime(2026, 11, 2, tzinfo=timezone.utc), "new neural 2", settings
        ),
        _paper_chunk(
            "2510.00001", datetime(2025, 10, 1, tzinfo=timezone.utc), "mid neural", settings
        ),
        _book_chunk("book neural"),
    ]


class TestFilters:
    def test_request_fields_reach_the_filter(self) -> None:
        request = QueryRequest(
            question="q", source_type="paper", published_after=date(2026, 1, 1), latest_papers=3
        )
        filters = filter_from_request(request)
        assert (filters.source_type, filters.published_after, filters.latest_papers) == (
            "paper",
            date(2026, 1, 1),
            3,
        )

    def test_latest_papers_cannot_be_books(self) -> None:
        with pytest.raises(ValidationError):
            QueryRequest(question="q", source_type="book", latest_papers=3)
        with pytest.raises(ValidationError):
            RetrievalFilter(source_type="book", latest_papers=3)

    def test_books_are_matched_as_not_papers(self) -> None:
        qfilter = to_qdrant_filter(RetrievalFilter(source_type="book"))
        assert qfilter.must == [] and qfilter.must_not[0].key == "source_type"

    def test_a_date_and_ids_become_conditions(self) -> None:
        qfilter = to_qdrant_filter(
            RetrievalFilter(published_after=date(2026, 1, 1), arxiv_ids=["2611.00001"])
        )
        keys = [c.key for c in qfilter.must]
        assert keys == ["published_at", "arxiv_id"]


async def _retriever(settings: Settings) -> HybridRetriever:
    client = AsyncQdrantClient(location=":memory:")
    dense, sparse = collection_schema(settings)
    await client.create_collection(
        settings.qdrant_collection, vectors_config=dense, sparse_vectors_config=sparse
    )
    from pipeline.vector_store import build_points

    points = build_points(_corpus(settings), BM25SparseEncoder(settings), settings)
    await client.upsert(settings.qdrant_collection, points=points)
    return HybridRetriever(client, FakeEmbedder(), BM25SparseEncoder(settings), settings)


class TestPaperRetrieval:
    def _texts(self, settings: Settings, filters: RetrievalFilter) -> set[str]:
        async def run() -> set[str]:
            retriever = await _retriever(settings)
            hits = await retriever.retrieve("neural", "rid", filters=filters, limit=10)
            return {h.chunk.text for h in hits}

        return asyncio.run(run())

    def test_source_type(self, settings: Settings) -> None:
        assert self._texts(settings, RetrievalFilter(source_type="book")) == {"book neural"}
        papers = self._texts(settings, RetrievalFilter(source_type="paper"))
        assert "book neural" not in papers and len(papers) == 4

    def test_published_after(self, settings: Settings) -> None:
        texts = self._texts(settings, RetrievalFilter(published_after=date(2025, 1, 1)))
        assert texts == {"new neural", "new neural 2", "mid neural"}

    def test_latest_n_papers(self, settings: Settings) -> None:
        assert self._texts(settings, RetrievalFilter(latest_papers=1)) == {
            "new neural",
            "new neural 2",
        }
        texts = self._texts(settings, RetrievalFilter(latest_papers=2))
        assert texts == {"new neural", "new neural 2", "mid neural"}

    def test_latest_n_papers_within_a_date_window_can_be_empty(self, settings: Settings) -> None:
        filters = RetrievalFilter(latest_papers=2, published_after=date(2027, 1, 1))
        assert self._texts(settings, filters) == set()


class TestPaperCitations:
    def test_label(self) -> None:
        meta = _meta(source_type="paper", arxiv_id="1706.03762")
        assert citation_label(meta) == "arXiv:1706.03762 §3.2 p.4"
        meta = _meta(source_type="paper", arxiv_id="1706.03762", section="A.1 Proofs", page_end=5)
        assert citation_label(meta) == "arXiv:1706.03762 §A.1 pp.4–5"
        meta = _meta(
            source_type="paper", arxiv_id="1706.03762", section="Abstract", page_start=1, page_end=1
        )
        assert citation_label(meta) == "arXiv:1706.03762 Abstract p.1"

    def test_a_book_label_is_unchanged(self) -> None:
        assert citation_label(_meta()) == (
            "Attention Is All You Need → 3 Model Architecture → p. 4"
        )

    def test_prompt_header_and_citation_fields(self) -> None:
        meta = _meta(
            source_type="paper",
            arxiv_id="1706.03762",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            published_at=datetime(2017, 6, 12, tzinfo=timezone.utc),
        )
        chunks = [ScoredChunk(chunk=Chunk(text="Attention maps queries.", metadata=meta), score=1)]
        header = format_sources(chunks).splitlines()[0]
        assert header == (
            "[S1] Paper: Attention Is All You Need (arXiv:1706.03762, Vaswani et al., 2017) | "
            "3.2 Attention | p. 4"
        )
        _, citations = finalize_citations("It maps queries [S1].", chunks)
        assert (citations[0].source_type, citations[0].arxiv_id) == ("paper", "1706.03762")
        assert citations[0].label == "arXiv:1706.03762 §3.2 p.4"


# ---------------------------------------------------------------------------
# Re-ingest, the registry
# ---------------------------------------------------------------------------


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(location=":memory:")


def _count(client: QdrantClient, collection: str) -> dict[str, int]:
    points, _ = client.scroll(collection, limit=100, with_payload=True)
    counts: dict[str, int] = {}
    for p in points:
        key = str(p.payload.get("source_id") or p.payload["book"])
        counts[key] = counts.get(key, 0) + 1
    return counts


class TestReingest:
    def test_a_new_version_replaces_the_old_one_and_spares_books(
        self, qdrant: QdrantClient, settings: Settings
    ) -> None:
        ensure_collection(qdrant, settings)
        book = _book_chunk("book text").model_copy(deep=True)
        book.metadata.book = "Paper 2401.00001"  # a book sharing the paper's title
        old = _paper_chunk("2401.00001", datetime(2024, 1, 5, tzinfo=timezone.utc), "v1", settings)
        upsert_chunks(qdrant, [book, old], settings)

        new = _paper_chunk("2401.00001", datetime(2024, 1, 5, tzinfo=timezone.utc), "v2", settings)
        new.metadata.source_id = "arxiv:2401.00001v2"
        new.metadata.source_path = "/papers/2401.00001v2.pdf"
        written = upsert_chunks(qdrant, [new], settings)
        delete_book_chunks(
            qdrant,
            new.metadata.source_path,
            new.metadata.book,
            settings,
            keep_ids=written,
            arxiv_id="2401.00001",
        )
        assert _count(qdrant, settings.qdrant_collection) == {
            "Paper 2401.00001": 1,  # the book
            "arxiv:2401.00001v2": 1,
        }

    def test_a_book_reingest_never_deletes_a_paper(
        self, qdrant: QdrantClient, settings: Settings
    ) -> None:
        ensure_collection(qdrant, settings)
        paper = _paper_chunk("2401.00001", datetime(2024, 1, 5, tzinfo=timezone.utc), "p", settings)
        upsert_chunks(qdrant, [paper], settings)
        delete_book_chunks(qdrant, "/books/other.pdf", paper.metadata.book, settings)
        assert _count(qdrant, settings.qdrant_collection) == {"arxiv:2401.00001v1": 1}

    def test_the_record_replaces_a_paper_by_arxiv_id(
        self, qdrant: QdrantClient, settings: Settings
    ) -> None:
        ensure_collection(qdrant, settings)
        name = settings.qdrant_collection
        record_book(qdrant, name, {"title": "T", "source_path": "/b.pdf", "type": "book"})
        old = {"title": "Old", "source_path": "/p/1v1.pdf", "arxiv_id": "1", "type": "paper"}
        record_book(qdrant, name, old)
        record_book(qdrant, name, {**old, "title": "T", "source_path": "/p/1v2.pdf"})
        books = get_build(qdrant, settings, name).books
        assert sorted((b["title"], b["source_path"]) for b in books) == [
            ("T", "/b.pdf"),  # a book with the same title stays
            ("T", "/p/1v2.pdf"),
        ]


class TestRegistryBuildsPapers:
    def test_a_rebuild_ingests_papers_with_their_saved_metadata(
        self, qdrant: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        pdf = tmp_path / "1706.03762v7.pdf"
        pdf.write_bytes(b"%PDF paper")
        write_metadata(pdf, _paper())
        book = tmp_path / "prml.pdf"
        book.write_bytes(b"%PDF book")
        calls: list[tuple[str, PaperMetadata | None]] = []

        def ingest(pdf_path, title, *, collection, paper=None):
            calls.append((title, paper))
            chunk = _book_chunk(f"{title} text")
            ensure_collection(qdrant, settings.model_copy(update={"qdrant_collection": collection}))
            upsert_chunks(
                qdrant, [chunk], settings.model_copy(update={"qdrant_collection": collection})
            )
            return {"status": "ok"}

        sources = [
            BookSource("PRML", str(book)),
            BookSource("Attention", str(pdf), arxiv_id="1706.03762"),
        ]
        build(qdrant, settings, sources, ingest)
        assert calls == [("PRML", None), ("Attention", _paper())]

    def test_a_paper_without_metadata_is_refused_before_building(
        self, qdrant: QdrantClient, settings: Settings, tmp_path: Path
    ) -> None:
        pdf = tmp_path / "1706.03762v7.pdf"
        pdf.write_bytes(b"%PDF paper")
        with pytest.raises(RegistryError, match="No arXiv metadata"):
            build(qdrant, settings, [BookSource("A", str(pdf), "1706.03762")], lambda *a, **k: {})
        assert not qdrant.get_collections().collections  # nothing was created


# ---------------------------------------------------------------------------
# The catalog and the orchestration
# ---------------------------------------------------------------------------


class TestPaperCatalog:
    def test_dedupes_on_id_and_version(self, settings: Settings, tmp_path: Path) -> None:
        async def run() -> None:
            database = await metadata_store(tmp_path / "meta.db", settings)
            repo = PaperRepository(database.sessions)
            assert await repo.upsert_many([_paper(license=None), _paper(version=6)]) == (2, 0)
            assert await repo.upsert_many([_paper(title="Renamed", license=None)]) == (0, 1)
            assert await repo.count() == 2
            latest = await repo.get("1706.03762")
            assert (latest.version, latest.title) == (7, "Renamed")
            assert latest.primary_category == "cs.CL"

            await repo.mark_in_library(
                _paper(), source_id=None, references=["[1] x"], cited_arxiv_ids=["1607.06450"]
            )
            row = await repo.get("1706.03762", 7)
            assert row.license == _paper().license
            assert (row.reference_list, row.cited_arxiv_ids) == (["[1] x"], ["1607.06450"])
            assert await repo.upsert_many([_paper(license=None)]) == (0, 1)
            assert (await repo.get("1706.03762", 7)).license == _paper().license  # kept
            assert [r.version for r in await repo.recent(category="cs.CL")] == [7, 6]
            await database.aclose()

        asyncio.run(run())


class FakeArxiv:
    """ArxivClient stand-in: known papers, a license, and PDFs written to disk."""

    def __init__(self, papers: list[PaperMetadata], fail: set[str] = frozenset()) -> None:
        self.papers = {p.arxiv_id: p for p in papers}
        self.fail = fail
        self.downloads: list[str] = []

    def fetch(self, ids: list[str]) -> list[PaperMetadata]:
        return [self.papers[parse_arxiv_id(i)[0]] for i in ids]

    def search(self, **kwargs) -> list[PaperMetadata]:
        self.search_args = kwargs
        return list(self.papers.values())

    def fetch_license(self, arxiv_id: str) -> str:
        return "http://creativecommons.org/licenses/by/4.0/"

    def download_pdf(self, paper: PaperMetadata, directory: Path, max_bytes: int) -> Path:
        if paper.arxiv_id in self.fail:
            raise ArxivError("download failed")
        self.downloads.append(paper.arxiv_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{paper.file_stem}.pdf"
        path.write_bytes(b"%PDF-1.5")
        return path


class TestAddToLibrary:
    def test_adds_skips_and_reports_failures(self, settings: Settings) -> None:
        papers = [_paper("1706.03762"), _paper("2005.11401", 4), _paper("2401.00001", 1)]
        arxiv = FakeArxiv(papers, fail={"2401.00001"})
        ingested: list[PaperMetadata] = []

        def ingest(pdf_path, title, *, paper):
            ingested.append(paper)
            return {"status": "ok", "chunks_indexed": 12, "references": [], "sha256": None}

        result = add_to_library(
            arxiv,
            settings,
            ["1706.03762", "2005.11401", "2401.00001"],
            ingest,
            indexed={"arxiv:2005.11401v4"},
        )
        assert result.added == ["1706.03762v7: 12 chunks, 'Attention Is All You Need'"]
        assert result.skipped == ["2005.11401v4"]
        assert result.failed == ["2401.00001v1: download failed"]
        assert ingested[0].license == "http://creativecommons.org/licenses/by/4.0/"
        saved = read_metadata(settings.arxiv_papers_dir / "1706.03762v7.pdf")
        assert saved == ingested[0]  # what a rebuild will re-ingest with

    def test_force_reingests_an_indexed_version(self, settings: Settings) -> None:
        arxiv = FakeArxiv([_paper()])
        ok = {"status": "ok", "chunks_indexed": 1, "references": []}
        result = add_to_library(
            arxiv,
            settings,
            ["1706.03762"],
            lambda *a, **k: ok,
            force=True,
            indexed={"arxiv:1706.03762v7"},
        )
        assert result.added and not result.skipped

    def test_records_the_paper_in_the_catalog(self, tmp_path: Path) -> None:
        db = tmp_path / "meta.db"
        settings = make_settings(
            tmp_path,
            arxiv_papers_dir=tmp_path / "papers",
            database_url=f"sqlite+aiosqlite:///{db.as_posix()}",
        )
        asyncio.run(_create_tables(db, settings))
        refs = ["[1] see arXiv:1607.06450"]

        def ingest(pdf_path, title, *, paper):
            return {"status": "ok", "chunks_indexed": 3, "references": refs, "sha256": "a" * 64}

        add_to_library(FakeArxiv([_paper()]), settings, ["1706.03762"], ingest, indexed=set())

        async def check() -> None:
            database = await metadata_store(db, settings)
            row = await PaperRepository(database.sessions).get("1706.03762", 7)
            assert row.source_id is not None and row.cited_arxiv_ids == ["1607.06450"]
            await database.aclose()

        asyncio.run(check())


async def _create_tables(db: Path, settings: Settings) -> None:
    database = await metadata_store(db, settings)
    await database.aclose()


class TestSync:
    def test_needs_the_database(self, settings: Settings) -> None:
        with pytest.raises(PapersError, match="DATABASE_URL"):
            sync_catalog(
                FakeArxiv([]), settings, category="cs.LG", query=None, since=date(2026, 11, 1)
            )

    def test_stores_and_dedupes(self, tmp_path: Path) -> None:
        db = tmp_path / "meta.db"
        settings = make_settings(tmp_path, database_url=f"sqlite+aiosqlite:///{db.as_posix()}")
        asyncio.run(_create_tables(db, settings))
        arxiv = FakeArxiv([_paper("2611.00001", 1), _paper("2611.00002", 1)])
        first = sync_catalog(arxiv, settings, category="cs.LG", query=None, since=date(2026, 11, 1))
        again = sync_catalog(arxiv, settings, category="cs.LG", query=None, since=date(2026, 11, 1))
        assert (first.fetched, first.added, first.updated) == (2, 2, 0)
        assert (again.added, again.updated) == (0, 2)
        assert arxiv.search_args["category"] == "cs.LG"

    def test_default_window(self, settings: Settings) -> None:
        assert default_since(settings, today=date(2026, 12, 1)) == date(2026, 11, 28)


class TestCli:
    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["--ids", "1706.03762", "--category", "cs.LG"],
            ["--ids", "1706.03762", "--since", "2026-11-01"],
            ["--category", "cs.LG", "--metadata-only"],
            ["--category", "cs.LG", "--since", "yesterday"],
        ],
    )
    def test_rejects_mixed_or_missing_arguments(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit):
            cli(argv)

    def test_accepts_a_sync_and_an_add(self) -> None:
        args = build_parser().parse_args(["--category", "cs.LG", "--since", "2026-11-28"])
        assert (args.category, args.since) == ("cs.LG", date(2026, 11, 28))
        args = build_parser().parse_args(["--ids", "1706.03762", "2005.11401v4"])
        assert args.ids == ["1706.03762", "2005.11401v4"]

    def test_a_sync_without_a_database_exits_with_an_error(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, settings: Settings
    ) -> None:
        monkeypatch.setattr("pipeline.papers.get_settings", lambda: settings)
        assert cli(["--category", "cs.LG"]) == 2
        assert "DATABASE_URL" in capsys.readouterr().err
