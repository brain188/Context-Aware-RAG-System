"""Small-to-big context: widen each reranked chunk with its neighbours before generation.

Retrieval and grading work on small chunks, which keeps ranking precise. A
derivation or a multi-step procedure, though, is often cut across two or three
chunks of one section, and the reranked chunk holds only part of it. Before
the answer prompt is built, each hit is widened with the chunks next to it in
the same section (nearest first, best-ranked hit first) until
CONTEXT_TOKEN_BUDGET is reached.

Neighbours come from one Qdrant scroll, keyed on the `section_id` and
`chunk_index` the pipeline records. Hits whose widened runs touch are merged
into one excerpt, and the overlap that the chunker repeats between consecutive
chunks is removed, so no text reaches the model twice. Each excerpt keeps the
best hit's id and score; its page range covers every chunk in it, so a citation
names the pages its text came from.

Chunks ingested before neighbour links existed pass through unchanged, and so
does everything when Qdrant fails (WARNING): expansion only ever adds context.
"""

from dataclasses import dataclass, field

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range

from app.config import Settings, get_logger
from app.llm.rate_limiter import estimate_tokens
from app.models import Chunk, ScoredChunk
from app.retrieval.errors import VectorStoreError
from app.retrieval.hybrid_retriever import payload_to_chunk

logger = get_logger(__name__)

# The chunker repeats ~CHUNK_OVERLAP_TOKENS between consecutive chunks of one section;
# overlaps are found by matching this many leading characters of the next chunk.
_OVERLAP_PROBE_CHARS = 32


@dataclass
class Expansion:
    """The excerpts for the answer prompt and how they were built."""

    chunks: list[ScoredChunk]  # one per excerpt, in rank order; source i is chunks[i - 1]
    members: list[list[str]] = field(default_factory=list)  # chunk ids per excerpt, in order
    added: list[str] = field(default_factory=list)  # neighbour ids that were not hits
    tokens: int = 0  # estimated LLM tokens of all excerpts

    @classmethod
    def unchanged(cls, hits: list[ScoredChunk]) -> "Expansion":
        return cls(
            chunks=list(hits),
            members=[[h.chunk.chunk_id] for h in hits],
            tokens=estimate_tokens(*(h.chunk.text for h in hits)),
        )


def join_chunks(texts: list[str]) -> str:
    """Join consecutive chunks of one section, dropping the text each repeats from the last.

    Without a detectable overlap, the pieces are joined with a newline.
    """
    if not texts:
        return ""
    joined = texts[0]
    for text in texts[1:]:
        joined += _remainder(joined, text)
    return joined


def _remainder(previous: str, text: str) -> str:
    """The part of *text* not already at the end of *previous* (with a separator if none)."""
    probe = text[:_OVERLAP_PROBE_CHARS]
    if len(probe) == _OVERLAP_PROBE_CHARS:
        start = previous.find(probe, max(0, len(previous) - len(text)))
        while start != -1:
            tail = previous[start:]
            if text.startswith(tail):
                return text[len(tail) :]
            start = previous.find(probe, start + 1)
    return "\n" + text


def _expandable(chunk: Chunk) -> bool:
    return chunk.metadata.section_id is not None and chunk.metadata.chunk_index is not None


class ContextExpander:
    """Widen reranked chunks with same-section neighbours, within a token budget."""

    def __init__(self, client: AsyncQdrantClient, settings: Settings) -> None:
        self._client = client
        self._collection = settings.qdrant_collection
        self._neighbours = settings.context_max_neighbours
        self._budget = settings.context_token_budget

    async def expand(self, hits: list[ScoredChunk], request_id: str) -> Expansion:
        """Return the excerpts to generate from; never raises for Qdrant failures."""
        targets = [h for h in hits if _expandable(h.chunk)]
        if self._neighbours == 0 or not targets:
            return Expansion.unchanged(hits)
        try:
            fetched = await self._fetch_windows(targets)
        except (UnexpectedResponse, ResponseHandlingException, VectorStoreError) as exc:
            logger.warning("Context expansion skipped: %s", exc, extra={"request_id": request_id})
            return Expansion.unchanged(hits)
        expansion = self._build(hits, fetched)
        logger.info(
            "Context expanded: excerpts=%d added_chunks=%d est_tokens=%d",
            len(expansion.chunks),
            len(expansion.added),
            expansion.tokens,
            extra={"request_id": request_id},
        )
        return expansion

    async def _fetch_windows(self, targets: list[ScoredChunk]) -> list[Chunk]:
        """Every chunk within CONTEXT_MAX_NEIGHBOURS positions of a hit, in its section."""
        w = self._neighbours
        windows = [
            Filter(
                must=[
                    FieldCondition(
                        key="section_id", match=MatchValue(value=h.chunk.metadata.section_id)
                    ),
                    FieldCondition(
                        key="chunk_index",
                        range=Range(
                            gte=h.chunk.metadata.chunk_index - w,
                            lte=h.chunk.metadata.chunk_index + w,
                        ),
                    ),
                ]
            )
            for h in targets
        ]
        points, _ = await self._client.scroll(
            self._collection,
            scroll_filter=Filter(should=windows),
            limit=len(targets) * (2 * w + 1),
            with_payload=True,
            with_vectors=False,
        )
        return [payload_to_chunk(p.id, p.payload) for p in points]

    def _build(self, hits: list[ScoredChunk], fetched: list[Chunk]) -> Expansion:
        # Each section's known chunks in reading order: the fetched windows plus the hits.
        by_id = {c.chunk_id: c for c in fetched}
        by_id.update({h.chunk.chunk_id: h.chunk for h in hits if _expandable(h.chunk)})
        sections: dict[str, list[Chunk]] = {}
        for chunk in by_id.values():
            if _expandable(chunk):
                sections.setdefault(chunk.metadata.section_id, []).append(chunk)
        for chunks in sections.values():
            chunks.sort(key=lambda c: c.metadata.chunk_index)
        position = {
            c.chunk_id: (sid, i) for sid, chunks in sections.items() for i, c in enumerate(chunks)
        }

        rank = {h.chunk.chunk_id: r for r, h in enumerate(hits)}
        included: dict[str, set[int]] = {sid: set() for sid in sections}
        for h in hits:
            if h.chunk.chunk_id in position:
                sid, i = position[h.chunk.chunk_id]
                included[sid].add(i)
        remaining = self._budget - estimate_tokens(
            *{h.chunk.chunk_id: h.chunk.text for h in hits}.values()
        )

        # Nearest neighbours first, in rank order; a run only grows outward, so each
        # excerpt stays one contiguous stretch of its section.
        for distance in range(1, self._neighbours + 1):
            for h in hits:
                if h.chunk.chunk_id not in position:
                    continue
                sid, i = position[h.chunk.chunk_id]
                for j in (i + distance, i - distance):
                    inner = j - 1 if j > i else j + 1
                    if not 0 <= j < len(sections[sid]) or j in included[sid]:
                        continue
                    if inner not in included[sid]:
                        continue  # a nearer neighbour did not fit, so this one would leave a gap
                    cost = estimate_tokens(sections[sid][j].text)
                    if cost > remaining:
                        continue
                    included[sid].add(j)
                    remaining -= cost

        return self._excerpts(hits, sections, included, position, rank)

    @staticmethod
    def _excerpts(
        hits: list[ScoredChunk],
        sections: dict[str, list[Chunk]],
        included: dict[str, set[int]],
        position: dict[str, tuple[str, int]],
        rank: dict[str, int],
    ) -> Expansion:
        """One excerpt per contiguous run of included chunks; others pass through."""
        by_hit = {h.chunk.chunk_id: h for h in hits}
        excerpts: list[tuple[int, ScoredChunk, list[str]]] = []
        for sid, chunks in sections.items():
            run: list[int] = []
            for i in sorted(included[sid]) + [None]:
                if run and (i is None or i != run[-1] + 1):
                    members = [chunks[k] for k in run]
                    best = min(
                        (m for m in members if m.chunk_id in rank), key=lambda m: rank[m.chunk_id]
                    )
                    meta = best.metadata.model_copy(
                        update={
                            "page_start": min(m.metadata.page_start for m in members),
                            "page_end": max(m.metadata.page_end for m in members),
                        }
                    )
                    text = join_chunks([m.text for m in members])
                    scored = ScoredChunk(
                        chunk=Chunk(chunk_id=best.chunk_id, text=text, metadata=meta),
                        score=by_hit[best.chunk_id].score,
                    )
                    excerpts.append((rank[best.chunk_id], scored, [m.chunk_id for m in members]))
                    run = []
                if i is not None:
                    run.append(i)
        for h in hits:
            if h.chunk.chunk_id not in position:  # no neighbour links: as retrieved
                excerpts.append((rank[h.chunk.chunk_id], h, [h.chunk.chunk_id]))
        excerpts.sort(key=lambda e: e[0])

        hit_ids = set(rank)
        members = [m for _, _, m in excerpts]
        return Expansion(
            chunks=[e for _, e, _ in excerpts],
            members=members,
            added=[cid for m in members for cid in m if cid not in hit_ids],
            tokens=estimate_tokens(*(e.chunk.text for _, e, _ in excerpts)),
        )
