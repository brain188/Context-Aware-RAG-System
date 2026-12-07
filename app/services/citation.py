"""Source markers and citations.

The model sees retrieved chunks as numbered sources ([S1], [S2], …) and cites
them inline. Citations are built only from markers that point at a source we
actually provided, so a citation can never name a page that was not retrieved.

A book is cited as "Book → Chapter → pp. 12–14"; a paper as
"arXiv:1706.03762 §3.2 p.5", its section number read from the section title.

From prompt v3 on, each source reaches the LLM inside a delimited
<source id="S1" ...> block (the version's source_block template), and any
<source> tag inside the document text is escaped, so a document cannot close
its own block and pose as instructions (TASKLIST 1.10).
"""

import html
import re
from functools import lru_cache

from app.models import ChunkMetadata, Citation, ScoredChunk
from app.prompts import PromptNotFoundError, PromptTemplate, load_prompt

_MARKER_RE = re.compile(r"\[S(\d+)\]")
# What some models write instead of [S1]: 【S1】 or ［S1］ (CJK brackets), [ S1 ], and
# gpt-oss's 【S1†L5-L8】. normalize_markers() turns them all into [S1].
_MARKER_VARIANT_RE = re.compile(r"[\[【［]\s*S\s*(\d+)\s*(?:†[^\]】］]*)?[\]】］]")
# "3.2 Attention" -> "3.2"; "A.1 Proofs" -> "A.1" (the parser keeps the printed number).
_SECTION_NUMBER_RE = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d{1,2}){0,3})\.?\s")


def source_marker(index: int) -> str:
    """Marker for the 1-based source *index*, e.g. 1 → "[S1]"."""
    return f"[S{index}]"


def page_range(page_start: int, page_end: int) -> str:
    """Render a page range: "p. 12" or "pp. 12–14"."""
    if page_end <= page_start:
        return f"p. {page_start}"
    return f"pp. {page_start}–{page_end}"


def section_number(section: str) -> str | None:
    """The printed number of a section title ("3.2 Attention" -> "3.2"), if it has one."""
    match = _SECTION_NUMBER_RE.match(section)
    return match.group(1) if match else None


def _paper_pages(page_start: int, page_end: int) -> str:
    if page_end <= page_start:
        return f"p.{page_start}"
    return f"pp.{page_start}–{page_end}"


def citation_label(meta: ChunkMetadata) -> str:
    """Human-readable location: "Book → Chapter → pp. x–y", or "arXiv:ID §3.2 p.5"."""
    if meta.source_type == "paper" and meta.arxiv_id:
        number = section_number(meta.section)
        where = f"§{number}" if number else meta.section
        return f"arXiv:{meta.arxiv_id} {where} {_paper_pages(meta.page_start, meta.page_end)}"
    return f"{meta.book} → {meta.chapter} → {page_range(meta.page_start, meta.page_end)}"


def _paper_byline(meta: ChunkMetadata) -> str:
    """'arXiv:1706.03762, Vaswani et al., 2017' for a source header."""
    parts = [f"arXiv:{meta.arxiv_id}"]
    if meta.authors:
        surname = meta.authors[0].split()[-1]
        parts.append(f"{surname} et al." if len(meta.authors) > 1 else surname)
    if meta.published_at is not None:
        parts.append(str(meta.published_at.year))
    return ", ".join(parts)


# "<source", "</source" and "< / source" in any case: what could open or close a block.
_SOURCE_TAG = re.compile(r"<(\s*/?\s*)source\b", re.IGNORECASE)


def escape_source_text(text: str) -> str:
    """Neutralize source tags inside document text ("</source>" -> "&lt;/source>")."""
    return _SOURCE_TAG.sub(r"&lt;\1source", text)


@lru_cache(maxsize=16)
def _source_block(version: str) -> PromptTemplate | None:
    """The version's delimited source template, or None for versions before v3."""
    try:
        return load_prompt("source_block", version)
    except PromptNotFoundError:
        return None


def _location(meta: ChunkMetadata) -> str:
    pages = page_range(meta.page_start, meta.page_end)
    if meta.source_type == "paper" and meta.arxiv_id:
        return f"{_paper_byline(meta)} | {meta.section} | {pages}"
    return f"{meta.chapter} | {meta.section} | {pages}"


def format_sources(chunks: list[ScoredChunk], version: str | None = None) -> str:
    """Render chunks as numbered sources for a prompt.

    With a prompt *version* that has a source_block template (v3 on), each source is
    a delimited block with escaped text; otherwise (v1, v2) a header line per source.
    """
    template = _source_block(version) if version else None
    if template is not None:
        return "\n\n".join(
            template.render(
                source_id=f"S{i}",
                document=html.escape(scored.chunk.metadata.book, quote=True),
                location=html.escape(_location(scored.chunk.metadata), quote=True),
                text=escape_source_text(scored.chunk.text.strip()),
            )
            for i, scored in enumerate(chunks, start=1)
        )
    blocks = []
    for i, scored in enumerate(chunks, start=1):
        meta = scored.chunk.metadata
        pages = page_range(meta.page_start, meta.page_end)
        if meta.source_type == "paper" and meta.arxiv_id:
            header = (
                f"{source_marker(i)} Paper: {meta.book} ({_paper_byline(meta)}) | "
                f"{meta.section} | {pages}"
            )
        else:
            header = f"{source_marker(i)} {meta.book} | {meta.chapter} | {meta.section} | {pages}"
        blocks.append(f"{header}\n{scored.chunk.text.strip()}")
    return "\n\n".join(blocks)


def normalize_markers(text: str) -> str:
    """Rewrite marker variants (【S1】, ［S1］, [ S1 ], 【S1†L5】) as [S1]."""
    return _MARKER_VARIANT_RE.sub(lambda m: f"[S{m.group(1)}]", text)


def cited_indices(text: str, source_count: int) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) 1-based source indices cited in *text*, each in first-seen order."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in _MARKER_RE.finditer(normalize_markers(text)):
        index = int(match.group(1))
        bucket = valid if 1 <= index <= source_count else invalid
        if index not in bucket:
            bucket.append(index)
    return valid, invalid


def has_valid_marker(text: str, source_count: int) -> bool:
    """True if *text* cites at least one source that exists."""
    return bool(cited_indices(text, source_count)[0])


def _location_key(meta: ChunkMetadata) -> tuple[str, str, str, int, int]:
    return (meta.book, meta.chapter, meta.section, meta.page_start, meta.page_end)


def finalize_citations(text: str, chunks: list[ScoredChunk]) -> tuple[str, list[Citation]]:
    """Clean the answer's markers and build its citation list.

    Markers for sources that do not exist are removed. Sources at the same
    location (e.g. overlapping chunks of one page) are merged into the first
    marker that cites them. Citations are ordered by first appearance.
    """
    text = normalize_markers(text)
    valid, _ = cited_indices(text, len(chunks))
    canonical: dict[int, int] = {}  # cited index -> index of the first source at its location
    first_at_location: dict[tuple[str, str, str, int, int], int] = {}
    for index in valid:
        key = _location_key(chunks[index - 1].chunk.metadata)
        canonical[index] = first_at_location.setdefault(key, index)

    def _replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return source_marker(canonical[index]) if index in canonical else ""

    cleaned = _MARKER_RE.sub(_replace, text)
    # Merging can leave a marker repeated back to back ("[S1][S1]").
    cleaned = re.sub(r"(\[S\d+\])(?:\1)+", r"\1", cleaned)

    citations = []
    for index in dict.fromkeys(canonical.values()):
        scored = chunks[index - 1]
        meta = scored.chunk.metadata
        citations.append(
            Citation(
                book=meta.book,
                chapter=meta.chapter,
                section=meta.section,
                page_start=meta.page_start,
                page_end=meta.page_end,
                chunk_id=scored.chunk.chunk_id,
                score=scored.score,
                label=citation_label(meta),
                marker=source_marker(index),
                source_type=meta.source_type,
                arxiv_id=meta.arxiv_id,
                source_id=meta.source_id,
            )
        )
    return cleaned.strip(), citations
