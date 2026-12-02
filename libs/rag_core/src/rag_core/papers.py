"""What the library knows about an arXiv paper, before and after its full text is indexed.

Every fetched paper becomes a PaperMetadata (title, authors, abstract,
categories, dates, license): the cheap tier, kept in the `papers` table as the
candidate pool for recommendations. Only papers added to the library are
downloaded and chunked; their chunks carry the same fields (rag_core.chunk).
"""

import re
from datetime import datetime

from pydantic import BaseModel, Field

# New-style ids ("1706.03762", "2401.12345v2") and old-style ones ("hep-th/9901001v1").
_ARXIV_ID = re.compile(
    r"^(?:arxiv:)?(?P<id>\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v(?P<version>\d+))?$",
    re.IGNORECASE,
)


class InvalidArxivIdError(ValueError):
    """Text that is not an arXiv identifier."""


def parse_arxiv_id(text: str) -> tuple[str, int | None]:
    """Split "2401.12345v2" (or "arXiv:2401.12345", an abs/pdf URL) into ("2401.12345", 2).

    The version is None when *text* names none.

    Raises:
        InvalidArxivIdError: if *text* is not an arXiv identifier.
    """
    candidate = text.strip()
    for prefix in ("https://", "http://"):
        if candidate.startswith(prefix):
            candidate = candidate.split("/abs/", 1)[-1].split("/pdf/", 1)[-1]
            break
    candidate = candidate.removesuffix(".pdf")
    match = _ARXIV_ID.match(candidate)
    if match is None:
        raise InvalidArxivIdError(f"Not an arXiv id: {text!r}")
    version = match.group("version")
    return match.group("id").lower(), int(version) if version else None


class PaperMetadata(BaseModel):
    """One version of one arXiv paper."""

    arxiv_id: str  # without version
    version: int = Field(ge=1)
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    categories: list[str] = Field(default_factory=list)  # primary category first
    published_at: datetime  # first version's submission time
    updated_at: datetime | None = None  # this version's submission time
    license: str | None = None  # None until fetched (the search API does not return it)
    doi: str | None = None
    comment: str | None = None
    journal_ref: str | None = None

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"

    @property
    def source_id(self) -> str:
        """The chunk payload's source_id: one per paper version."""
        return f"arxiv:{self.versioned_id}"

    @property
    def abs_url(self) -> str:
        return f"https://arxiv.org/abs/{self.versioned_id}"

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.versioned_id}"

    @property
    def file_stem(self) -> str:
        """A file name for this version (old-style ids contain a slash)."""
        return self.versioned_id.replace("/", "_")
