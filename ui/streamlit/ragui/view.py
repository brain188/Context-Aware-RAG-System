"""Pure helpers for the pages: request payloads, math markup, library grouping, labels."""

import re
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

SourceChoice = Literal["all", "book", "paper"]

MAX_PAGES_SHOWN = 3  # a citation spanning more pages shows its first ones

# \( x \) -> $x$ and \[ x \] -> $$x$$: Streamlit's Markdown renders $-delimited math (KaTeX).
_INLINE_MATH = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_DISPLAY_MATH = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)

STATUS_NOTES = {
    "low_confidence": ("warning", "Low confidence: check the citations and the flags below."),
    "not_covered": ("info", "Not covered in your library."),
}

JOB_STAGES = {
    "queued": "Waiting for the worker",
    "extract": "Reading the PDF",
    "structure": "Finding chapters and sections",
    "chunk": "Cutting chunks",
    "dedup": "Removing duplicates",
    "embed": "Embedding",
    "upload": "Writing to the index",
    "finalize": "Finishing",
    "done": "Done",
}


def markdown_math(text: str) -> str:
    """Turn LaTeX's \\( \\) and \\[ \\] delimiters into the $ and $$ Streamlit renders."""
    text = _DISPLAY_MATH.sub(lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text)
    return _INLINE_MATH.sub(lambda m: f"${m.group(1).strip()}$", text)


def flagged_lines(verification: dict[str, Any]) -> list[str]:
    """Markdown lines for the sentences the grounding check flagged, unsupported first."""
    flagged = sorted(
        verification.get("flagged") or [], key=lambda f: f.get("verdict") != "unsupported"
    )
    lines = []
    for item in flagged:
        label = "Not supported" if item.get("verdict") == "unsupported" else "Partly supported"
        markers = "".join(item.get("markers") or [])
        reason = f" ({item['reason']})" if item.get("reason") else ""
        lines.append(f"- **{label}** {markers}: {item.get('sentence', '')}{reason}")
    return lines


def new_session_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Scope:
    """What the reader limited the search to in the sidebar."""

    source: SourceChoice = "all"
    titles: list[str] = field(default_factory=list)
    chapter: str | None = None
    page_from: int | None = None
    page_to: int | None = None
    published_after: date | None = None
    latest_papers: int | None = None
    private: bool = False


def query_payload(question: str, session_id: str, scope: Scope) -> dict[str, Any]:
    """The POST /api/query body for *question* within *scope* (unset fields left out)."""
    payload: dict[str, Any] = {"question": question, "session_id": session_id}
    if scope.source != "all":
        payload["source_type"] = scope.source
    if scope.titles:
        payload["book_filter"] = scope.titles
    if scope.chapter:
        payload["chapter_filter"] = scope.chapter
    if scope.page_from is not None and scope.page_to is not None:
        payload["page_from"], payload["page_to"] = scope.page_from, scope.page_to
    if scope.source != "book":
        if scope.published_after is not None:
            payload["published_after"] = scope.published_after.isoformat()
        if scope.latest_papers:
            payload["latest_papers"] = scope.latest_papers
    if scope.private:
        payload["private"] = True
    return payload


def split_library(documents: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """(books, papers) from GET /api/library, each sorted by title."""
    books = [d for d in documents if d.get("source_type", "book") == "book"]
    papers = [d for d in documents if d.get("source_type") == "paper"]
    return books, papers


def titles_for(documents: list[dict[str, Any]], source: SourceChoice) -> list[str]:
    """The titles the reader can pick for the chosen source type."""
    books, papers = split_library(documents)
    chosen = {"all": books + papers, "book": books, "paper": papers}[source]
    return [d["title"] for d in chosen]


def citation_pages(citation: dict[str, Any]) -> list[int]:
    """The pages to show for a citation: its range, at most MAX_PAGES_SHOWN of them."""
    start, end = int(citation["page_start"]), int(citation["page_end"])
    return list(range(start, min(end, start + MAX_PAGES_SHOWN - 1) + 1))


def arxiv_url(citation: dict[str, Any]) -> str | None:
    """The arXiv page of a paper citation, else None."""
    arxiv_id = citation.get("arxiv_id")
    return f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None


def job_caption(job: dict[str, Any]) -> str:
    """One line for an ingest job: state, stage, and counts or the error."""
    state = job.get("state", "queued")
    if state == "succeeded":
        return f"Indexed {job.get('chunks_indexed', 0)} chunks into {job.get('collection')}."
    if state == "failed":
        return f"Failed: {job.get('error') or 'see the worker log'}"
    stage = JOB_STAGES.get(job.get("stage", ""), job.get("stage", ""))
    attempts = job.get("attempts", 0)
    retry = f" (attempt {attempts})" if attempts and attempts > 1 else ""
    return f"{stage}{retry}"


def is_finished(job: dict[str, Any] | None) -> bool:
    return job is None or job.get("state") in ("succeeded", "failed")
