"""Translate request-level retrieval constraints into Qdrant payload filters.

Pure functions only. Payload keys must match what pipeline/ingest.py writes.
"""

from datetime import datetime, time, timezone

from qdrant_client.models import (
    DatetimeRange,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    Range,
)

from app.models import QueryRequest, RetrievalFilter

_BOOK_KEY = "book"
_CHAPTER_KEY = "chapter"
_PAGE_START_KEY = "page_start"
_PAGE_END_KEY = "page_end"
_SOURCE_TYPE_KEY = "source_type"
_PUBLISHED_KEY = "published_at"
_ARXIV_ID_KEY = "arxiv_id"


def filter_from_request(request: QueryRequest) -> RetrievalFilter:
    """Build a RetrievalFilter from the scoping fields of a QueryRequest.

    An empty book_filter list means "no book restriction", not "match nothing".
    """
    return RetrievalFilter(
        books=request.book_filter or None,
        chapter=request.chapter_filter or None,
        page_from=request.page_from,
        page_to=request.page_to,
        source_type=request.source_type,
        published_after=request.published_after,
        latest_papers=request.latest_papers,
    )


def is_unfiltered(filters: RetrievalFilter | None) -> bool:
    """Return True when *filters* imposes no constraint at all."""
    return filters is None or not filters.model_dump(exclude_none=True)


def to_qdrant_filter(filters: RetrievalFilter | None) -> Filter | None:
    """Convert a RetrievalFilter into a Qdrant Filter, or None when unconstrained.

    A page range keeps chunks that *overlap* it, so a chunk spanning pages
    41-43 matches a request for pages 42-50. Books are matched as "not a paper",
    because chunks written before contract v2 carry no source_type. A date keeps
    papers only (books have no publication date). latest_papers is applied
    through arxiv_ids, which retrieval resolves first (HybridRetriever).
    """
    if filters is None or is_unfiltered(filters):
        return None

    conditions: list[FieldCondition] = []
    if filters.books:
        conditions.append(FieldCondition(key=_BOOK_KEY, match=MatchAny(any=filters.books)))
    if filters.chapter:
        conditions.append(FieldCondition(key=_CHAPTER_KEY, match=MatchValue(value=filters.chapter)))
    if filters.page_from is not None:
        conditions.append(FieldCondition(key=_PAGE_END_KEY, range=Range(gte=filters.page_from)))
    if filters.page_to is not None:
        conditions.append(FieldCondition(key=_PAGE_START_KEY, range=Range(lte=filters.page_to)))
    exclude: list[FieldCondition] = []
    if filters.source_type == "paper" or filters.latest_papers is not None:
        conditions.append(FieldCondition(key=_SOURCE_TYPE_KEY, match=MatchValue(value="paper")))
    elif filters.source_type == "book":
        exclude.append(FieldCondition(key=_SOURCE_TYPE_KEY, match=MatchValue(value="paper")))
    if filters.published_after is not None:
        start = datetime.combine(filters.published_after, time.min, tzinfo=timezone.utc)
        conditions.append(FieldCondition(key=_PUBLISHED_KEY, range=DatetimeRange(gte=start)))
    if filters.arxiv_ids is not None:
        conditions.append(FieldCondition(key=_ARXIV_ID_KEY, match=MatchAny(any=filters.arxiv_ids)))
    return Filter(must=conditions, must_not=exclude or None)
