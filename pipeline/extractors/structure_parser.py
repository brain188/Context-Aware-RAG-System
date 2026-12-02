"""Reconstruct document structure: book → chapter → section, or paper → section → subsection.

Headings come from the PDF outline when it has one, else from font signals
(see headings.py). Each section holds exactly the lines between its heading
and the next one, so sections never overlap and every section knows its
chapter and the pages its own text sits on.

Papers (parse_paper_structure) differ from books in three ways:
- Section titles carry their printed number ("3.2 Attention"), which citations
  show as §3.2. LaTeX outlines often omit it; it is read from the page.
- The front matter (title, authors, affiliations) is replaced by the abstract
  from arXiv, which is clean text.
- The reference list is cut out of the text: references match almost any query
  on keywords yet answer none. They are kept as entries on the parsed document
  (for co-citation later); an appendix after them is chunked as usual.
"""

import re
import time
from dataclasses import dataclass, field

from app.config import get_logger

from pipeline.extractors.headings import (
    Heading,
    PageLine,
    font_headings,
    norm,
    reads_like_title,
    toc_headings,
)
from pipeline.extractors.pdf_extractor import ExtractedDocument, LineInfo

logger = get_logger(__name__)


@dataclass
class StructuredSection:
    """A contiguous section of text with its hierarchical location."""

    chapter: str
    section: str
    page_start: int
    page_end: int
    text: str
    # (offset into text, page) where each page's text begins, in order. Lets the
    # chunker give each sub-chunk of a long section its own pages. Empty = unknown.
    page_offsets: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """Fully structured document ready for preprocessing and chunking."""

    book_title: str
    source_path: str
    sections: list[StructuredSection] = field(default_factory=list)
    # A paper's reference list, one entry per item, in order (not chunked).
    references: list[str] = field(default_factory=list)

    @property
    def chapter_count(self) -> int:
        return len({s.chapter for s in self.sections})

    @property
    def section_count(self) -> int:
        return len(self.sections)


def _section(chapter: str, section: str, lines: list[PageLine]) -> StructuredSection | None:
    """Join *lines* into a section (blank line between text blocks); None if no text."""
    parts: list[str] = []
    page_offsets: list[tuple[int, int]] = []
    position = 0
    for k, (page, line) in enumerate(lines):
        if k:
            separator = "\n\n" if line.block_start else "\n"
            parts.append(separator)
            position += len(separator)
        if not page_offsets or page_offsets[-1][1] != page:
            page_offsets.append((position, page))
        parts.append(line.text)
        position += len(line.text)
    text = "".join(parts)  # line texts are stripped, so offsets need no adjusting
    if not text.strip():
        return None
    return StructuredSection(
        chapter=chapter,
        section=section,
        page_start=lines[0][0],
        page_end=lines[-1][0],
        text=text,
        page_offsets=page_offsets,
    )


def _build_sections(lines: list[PageLine], headings: list[Heading]) -> list[StructuredSection]:
    """Cut the book's lines at each heading; text before the first one is front matter."""
    bounded = [h.line_index for h in headings] + [len(lines)]
    candidates = [_section("Preamble", "Front Matter", lines[: bounded[0]])]
    chapter = "Preamble"
    for heading, end in zip(headings, bounded[1:]):
        if heading.level == 1:
            chapter = heading.title
        section = heading.title
        candidates.append(_section(chapter, section, lines[heading.line_index : end]))
    return [s for s in candidates if s is not None]


def parse_structure(doc: ExtractedDocument, book_title: str) -> ParsedDocument:
    """Build a structured section list from a raw extracted document.

    Each StructuredSection carries its chapter name, section name, page range,
    and the text of its own lines. A document with no detectable headings
    becomes one "Full Document" section.

    Args:
        doc: Raw extraction result from pdf_extractor.
        book_title: Human-readable book title used as metadata.

    Returns:
        ParsedDocument whose sections cover the entire book text, in order.
    """
    start = time.perf_counter()
    lines: list[PageLine] = [(p.page_number, line) for p in doc.pages for line in p.lines]

    source = "outline"
    headings = toc_headings(doc.toc, lines, book_title)
    if not headings:
        source = "font signals"
        headings = font_headings(lines, doc.body_font_size)

    if headings:
        sections = _build_sections(lines, headings)
    else:
        logger.warning("'%s': no headings detected — treating as flat document.", book_title)
        flat = _section("Unknown Chapter", "Full Document", lines) if lines else None
        sections = [flat] if flat else []

    parsed = ParsedDocument(book_title=book_title, source_path=doc.source_path, sections=sections)
    _log_result(book_title, parsed, source, start)
    return parsed


def _log_result(book_title: str, parsed: ParsedDocument, source: str, start: float) -> None:
    elapsed = time.perf_counter() - start
    logger.info(
        "Parsed '%s' from %s: chapters=%d sections=%d elapsed_s=%.2f",
        book_title,
        source,
        parsed.chapter_count,
        parsed.section_count,
        elapsed,
    )
    if parsed.chapter_count < 3:
        logger.warning(
            "'%s': only %d chapter(s) detected — spot-check the ToC before proceeding to Phase 2.",
            book_title,
            parsed.chapter_count,
        )


# ---------------------------------------------------------------------------
# Papers
# ---------------------------------------------------------------------------

# "3", "3.2", "3.2.1", "A", "A.1" (an optional trailing period), printed before a title.
_SECTION_NUMBER = r"(?:\d{1,2}|[A-Z])(?:\.\d{1,2}){0,3}\.?"
_RE_BARE_NUMBER = re.compile(rf"^{_SECTION_NUMBER}$")
_RE_NUMBERED_TITLE = re.compile(rf"^(?P<number>{_SECTION_NUMBER})\s+(?P<title>\S.*)$")
_REFERENCE_TITLES = frozenset(
    {"references", "bibliography", "referencesandnotes", "literaturecited"}
)
_RE_NUMBERED_REFERENCE = re.compile(r"^\[\d{1,4}\]")
_RE_PAGE_NUMBER = re.compile(r"^\d{1,3}$")
_RE_CITED_ARXIV = re.compile(
    r"(?:arxiv(?:\s+preprint)?[:\s]*|abs/|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})",
    re.IGNORECASE,
)
_MAX_REFERENCES = 1000
_MAX_REFERENCE_CHARS = 1000


def _numbered_level(title: str) -> int | None:
    """1 for "3 Title" or "A Title", 2 for "3.2 Title"; None when the title has no number."""
    match = _RE_NUMBERED_TITLE.match(title)
    if match is None:
        return None
    return 1 if "." not in match.group("number").rstrip(".") else 2


def _is_heading_style(line: LineInfo, body: float) -> bool:
    return line.is_bold or line.font_size >= body * 1.15


def _with_printed_number(lines: list[PageLine], heading: Heading) -> Heading:
    """Prefix the number printed just before the title ("1" above "Introduction").

    The heading then starts at the number's line, so the number does not trail the
    previous section.
    """
    if _RE_NUMBERED_TITLE.match(heading.title) or heading.line_index == 0:
        return heading
    page, line = lines[heading.line_index]
    prev_page, prev = lines[heading.line_index - 1]
    same_heading = prev.is_bold or not line.block_start
    if prev_page == page and _RE_BARE_NUMBER.match(prev.text) and same_heading:
        number = prev.text.rstrip(".")
        return Heading(heading.line_index - 1, heading.level, f"{number} {heading.title}")
    return heading


def _numbered_font_headings(lines: list[PageLine], body: float) -> list[Heading]:
    """Numbered headings set in bold or larger type, for papers without an outline.

    Matches "3.2 Title" on one line, and a bare "3.2" with its title on the next line.
    """
    found: list[Heading] = []
    for i, (page, line) in enumerate(lines):
        if not _is_heading_style(line, body) or line.is_mono:
            continue
        match = _RE_NUMBERED_TITLE.match(line.text)
        if match and line.block_start and reads_like_title(match.group("title")):
            title = line.text
        elif _RE_BARE_NUMBER.match(line.text) and i + 1 < len(lines):
            next_page, nxt = lines[i + 1]
            if next_page != page or not _is_heading_style(nxt, body):
                continue
            if not reads_like_title(nxt.text):
                continue
            title = f"{line.text.rstrip('.')} {nxt.text}"
        else:
            continue
        found.append(Heading(line_index=i, level=_numbered_level(title) or 1, title=title))
    return found


def _paper_headings(doc: ExtractedDocument, lines: list[PageLine], title: str) -> list[Heading]:
    """Outline headings, else numbered and font-signal ones; each with its printed number."""
    headings = toc_headings(doc.toc, lines, title)
    if not headings:
        numbered = _numbered_font_headings(lines, doc.body_font_size)
        taken = {h.line_index for h in numbered} | {h.line_index + 1 for h in numbered}
        others = [h for h in font_headings(lines, doc.body_font_size) if h.line_index not in taken]
        # The paper's own title is printed large on page 1; it is not a section.
        headings = sorted(
            (h for h in numbered + others if not _is_paper_title(h.title, title)),
            key=lambda h: h.line_index,
        )
    headings = _repin_to_numbered(lines, headings)
    headings = [_with_printed_number(lines, h) for h in headings]
    return [Heading(h.line_index, _numbered_level(h.title) or h.level, h.title) for h in headings]


def _is_paper_title(heading: str, title: str) -> bool:
    printed, wanted = norm(heading), norm(title)
    return bool(printed) and (
        printed == wanted or (len(printed) > 10 and wanted.startswith(printed))
    )


def _repin_to_numbered(lines: list[PageLine], headings: list[Heading]) -> list[Heading]:
    """Move an outline heading from a figure label to the numbered heading printed later.

    A title such as "Scaled Dot-Product Attention" is often printed in a figure first,
    and the outline locator takes the first line that matches. When the same title is
    printed again before the next heading, right after a bare section number, that is
    the heading.
    """
    moved: list[Heading] = []
    end = len(lines)
    for heading in reversed(headings):  # last first: a moved heading widens the one before
        start = heading.line_index
        has_number = (
            start > 0
            and lines[start - 1][0] == lines[start][0]  # not the last page's page number
            and _RE_BARE_NUMBER.match(lines[start - 1][1].text)
        )
        if not has_number and not _RE_NUMBERED_TITLE.match(heading.title):
            target = norm(heading.title)
            for i in range(start + 1, end):
                page, line = lines[i]
                prev_page, prev = lines[i - 1]
                if (
                    norm(line.text) == target
                    and prev_page == page
                    and _RE_BARE_NUMBER.match(prev.text)
                ):
                    heading = Heading(i, heading.level, heading.title)
                    break
        moved.append(heading)
        end = heading.line_index
    return moved[::-1]


def _is_reference_title(text: str) -> bool:
    match = _RE_NUMBERED_TITLE.match(text)
    return norm(match.group("title") if match else text) in _REFERENCE_TITLES


def _references_span(
    lines: list[PageLine], headings: list[Heading], body: float
) -> tuple[int, int] | None:
    """[start, end) line indexes of the reference list, heading included; None if not found.

    It starts at a "References" heading (in the outline or printed in heading type) and
    ends at the next heading: an outline entry, or a line set like "References" itself
    (an appendix title such as "A Proofs").
    """
    first_body = headings[0].line_index if headings else 0
    start = next((h.line_index for h in headings if _is_reference_title(h.title)), None)
    if start is None:
        start = next(
            (
                i
                for i in range(first_body, len(lines))
                if lines[i][1].block_start
                and _is_heading_style(lines[i][1], body)
                and _is_reference_title(lines[i][1].text)
            ),
            None,
        )
    if start is None:
        return None
    head = lines[start][1]
    end = next((h.line_index for h in headings if h.line_index > start), len(lines))
    for i in range(start + 1, end):
        line = lines[i][1]
        same_style = abs(line.font_size - head.font_size) < 0.3 and line.is_bold == head.is_bold
        if (
            same_style
            and line.block_start
            and _is_heading_style(line, body)
            and reads_like_title(line.text)
            and not _RE_NUMBERED_REFERENCE.match(line.text)
        ):
            return start, i
    return start, end


def parse_references(lines: list[PageLine]) -> list[str]:
    """Split a reference list into entries.

    Numbered lists ("[12] ...") split at each number. Otherwise a new entry starts at a
    paragraph that follows a line ending in a period. Page numbers are dropped.
    """
    texts = [
        (line.text, line.block_start) for _, line in lines if not _RE_PAGE_NUMBER.match(line.text)
    ]
    numbered = sum(1 for text, _ in texts if _RE_NUMBERED_REFERENCE.match(text)) >= 3
    entries: list[str] = []
    for text, block_start in texts:
        if numbered:
            starts = bool(_RE_NUMBERED_REFERENCE.match(text))
        else:
            starts = block_start and (not entries or entries[-1].endswith("."))
        if starts or not entries:
            entries.append(text)
        else:
            joiner = "" if entries[-1].endswith("-") else " "
            entries[-1] = f"{entries[-1]}{joiner}{text}"
    return [e[:_MAX_REFERENCE_CHARS] for e in entries[:_MAX_REFERENCES]]


def cited_arxiv_ids(references: list[str]) -> list[str]:
    """arXiv ids the references cite, in order of first citation."""
    found: dict[str, None] = {}
    for entry in references:
        for match in _RE_CITED_ARXIV.finditer(entry):
            found.setdefault(match.group(1), None)
    return list(found)


def _cut_references(
    lines: list[PageLine], headings: list[Heading], body: float
) -> tuple[list[PageLine], list[Heading], list[str]]:
    """Remove the reference list from *lines*; return (lines, headings, reference entries)."""
    span = _references_span(lines, headings, body)
    if span is None:
        return lines, headings, []
    start, end = span
    references = parse_references(lines[start + 1 : end])
    removed = end - start
    kept = [h for h in headings if h.line_index < start or h.line_index >= end]
    if end < len(lines) and all(h.line_index != end for h in kept):
        appendix = lines[end][1].text  # the appendix title found by its type
        kept.append(Heading(end, _numbered_level(appendix) or 1, appendix))
    shifted = [
        h if h.line_index < start else Heading(h.line_index - removed, h.level, h.title)
        for h in kept
    ]
    return lines[:start] + lines[end:], sorted(shifted, key=lambda h: h.line_index), references


def _with_abstract(
    sections: list[StructuredSection], abstract: str | None, first_page: int
) -> list[StructuredSection]:
    """Replace the front matter (title, authors) with the abstract.

    The abstract from arXiv is preferred to the printed one (clean text, no
    affiliations). Without it, a printed "Abstract" section is kept, else the front
    matter is relabelled "Abstract". Sections before the first top-level heading
    become their own chapter instead of "Preamble".
    """
    front = sections[:1] if sections and sections[0].section == "Front Matter" else []
    rest = sections[len(front) :]
    printed = [s for s in rest if norm(s.section) == "abstract"]
    if abstract:
        rest = [s for s in rest if s not in printed]
        lead = [StructuredSection("Abstract", "Abstract", first_page, first_page, abstract)]
        lead[0].page_offsets = [(0, first_page)]
    elif printed or not front:
        lead = []
    else:
        front[0].section = "Abstract"
        lead = front
    for section in lead + rest:
        if section.chapter == "Preamble":
            section.chapter = section.section
    return lead + rest


def parse_paper_structure(
    doc: ExtractedDocument, title: str, abstract: str | None = None
) -> ParsedDocument:
    """Build a paper's sections: abstract, numbered sections, appendices; references apart.

    Args:
        doc: Raw extraction result from pdf_extractor.
        title: The paper's title (from arXiv), used as its document title.
        abstract: The abstract from arXiv. It replaces the front matter; when None,
            the front matter is kept as the "Abstract" section.

    Returns:
        ParsedDocument whose sections cover the paper minus its reference list, which
        is in `references`.
    """
    start_time = time.perf_counter()
    lines: list[PageLine] = [(p.page_number, line) for p in doc.pages for line in p.lines]
    headings = _paper_headings(doc, lines, title)
    lines, headings, references = _cut_references(lines, headings, doc.body_font_size)

    if headings:
        sections = _build_sections(lines, headings)
    else:
        logger.warning("'%s': no section headings detected — treating as flat paper.", title)
        flat = _section("Full Text", "Full Text", lines) if lines else None
        sections = [flat] if flat else []

    sections = _with_abstract(sections, abstract, doc.pages[0].page_number if doc.pages else 1)

    parsed = ParsedDocument(
        book_title=title, source_path=doc.source_path, sections=sections, references=references
    )
    logger.info(
        "Parsed paper '%s': sections=%d references=%d cited_arxiv=%d elapsed_s=%.2f",
        title,
        parsed.section_count,
        len(references),
        len(cited_arxiv_ids(references)),
        time.perf_counter() - start_time,
    )
    return parsed
