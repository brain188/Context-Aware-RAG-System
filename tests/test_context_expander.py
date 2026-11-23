"""app/services/context_expander.py: reranked chunks widened with same-section neighbours.

Qdrant local mode; chunks overlap the way the chunker cuts them.
"""

import logging
import uuid

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import Settings
from app.models import Chunk, ChunkMetadata, ScoredChunk
from app.services.context_expander import ContextExpander, Expansion, join_chunks

# One section's text, cut into five chunks that repeat ten words of the previous one.
_WORDS = [f"w{i:03d}" for i in range(400)]
_SECTION_TEXT = " ".join(_WORDS)
_WINDOWS = [(0, 100), (90, 190), (180, 280), (270, 370), (360, 400)]


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-key",
        **{"context_max_neighbours": 2, "context_token_budget": 100_000, **overrides},
    )


def _chunk(name: str, text: str, page: int, sid: str | None, index: int | None) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
        text=text,
        metadata=ChunkMetadata(
            book="Book",
            chapter="6 Regression",
            section="6.2.1 Simple Linear Regression" if sid == "s1" else "Other",
            page_start=page,
            page_end=page,
            source_path="/books/b.pdf",
            content_hash=name,
            section_id=sid,
            chunk_index=index,
        ),
    )


# s1: chunks 10..14 (pages 1..5); s2: the next section, chunks 15..16; one legacy chunk.
_S1 = [
    _chunk(f"s1-{k}", " ".join(_WORDS[a:b]), k + 1, "s1", 10 + k)
    for k, (a, b) in enumerate(_WINDOWS)
]
_S2 = [_chunk(f"s2-{k}", f"next section text {k} " * 20, 6 + k, "s2", 15 + k) for k in range(2)]
_LEGACY = _chunk("legacy", "an old chunk with no neighbour links", 9, None, None)


async def _client(chunks: list[Chunk] = _S1 + _S2 + [_LEGACY]) -> AsyncQdrantClient:
    settings = _settings()
    client = AsyncQdrantClient(location=":memory:")
    await client.create_collection(
        settings.qdrant_collection,
        vectors_config={"dense": VectorParams(size=2, distance=Distance.COSINE)},
    )
    await client.upsert(
        settings.qdrant_collection,
        points=[
            PointStruct(
                id=c.chunk_id,
                vector={"dense": [1.0, 0.0]},
                payload={**c.metadata.model_dump(), "text": c.text},
            )
            for c in chunks
        ],
    )
    return client


def _hits(*chunks: Chunk) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=c, score=1.0 - i / 10) for i, c in enumerate(chunks)]


async def _expand(hits: list[ScoredChunk], **settings) -> Expansion:
    return await ContextExpander(await _client(), _settings(**settings)).expand(hits, "req-1")


def _ids(*chunks: Chunk) -> list[str]:
    return [c.chunk_id for c in chunks]


class TestJoinChunks:
    def test_repeated_overlap_is_dropped(self) -> None:
        assert join_chunks([c.text for c in _S1]) == _SECTION_TEXT

    def test_pieces_without_overlap_are_joined_by_a_newline(self) -> None:
        assert join_chunks(["first part.", "second part."]) == "first part.\nsecond part."

    def test_empty(self) -> None:
        assert join_chunks([]) == ""


class TestExpand:
    @pytest.mark.asyncio
    async def test_hit_gets_its_nearest_neighbours_within_the_section(self) -> None:
        expansion = await _expand(_hits(_S1[2]), context_max_neighbours=1)
        [excerpt] = expansion.chunks
        assert excerpt.chunk.text == " ".join(_WORDS[90:370])
        assert excerpt.chunk.chunk_id == _S1[2].chunk_id  # citations still name the hit
        assert (excerpt.chunk.metadata.page_start, excerpt.chunk.metadata.page_end) == (2, 4)
        assert expansion.members == [_ids(_S1[1], _S1[2], _S1[3])]
        assert expansion.added == _ids(_S1[1], _S1[3])

    @pytest.mark.asyncio
    async def test_two_neighbours_per_side_recover_the_whole_section(self) -> None:
        expansion = await _expand(_hits(_S1[2]))
        assert expansion.chunks[0].chunk.text == _SECTION_TEXT
        assert expansion.chunks[0].score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_never_crosses_into_the_next_section(self) -> None:
        expansion = await _expand(_hits(_S1[4]))
        assert expansion.members == [_ids(_S1[2], _S1[3], _S1[4])]
        assert not set(_ids(*_S2)) & set(expansion.added)

    @pytest.mark.asyncio
    async def test_adjacent_hits_merge_into_one_excerpt_at_the_better_rank(self) -> None:
        other = _S2[0]
        expansion = await _expand(_hits(_S1[3], other, _S1[1]), context_max_neighbours=1)
        assert [e.chunk.chunk_id for e in expansion.chunks] == _ids(_S1[3], other)
        assert expansion.members[0] == _ids(*_S1)  # 1 and 3 each widened onto 2, then merged
        assert expansion.chunks[0].chunk.text == _SECTION_TEXT
        assert expansion.chunks[0].score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_budget_below_the_hits_adds_nothing(self) -> None:
        hits = _hits(_S1[2], _S2[0])
        expansion = await _expand(hits, context_token_budget=10)
        assert [e.chunk.text for e in expansion.chunks] == [h.chunk.text for h in hits]
        assert expansion.added == []

    @pytest.mark.asyncio
    async def test_budget_goes_to_the_best_hit_nearest_first(self) -> None:
        hits = _hits(_S1[2], _S2[0])
        hit_tokens = Expansion.unchanged(hits).tokens
        one_neighbour = len(_S1[3].text) // 4
        expansion = await _expand(hits, context_token_budget=hit_tokens + one_neighbour)
        assert expansion.added == [_S1[3].chunk_id]  # the next chunk of the top hit

    @pytest.mark.asyncio
    async def test_a_skipped_neighbour_is_never_jumped_over(self) -> None:
        big = _chunk("big", "big " * 2000, 2, "s1", 11)
        small = _chunk("small", "small text", 1, "s1", 10)
        hit = _chunk("hit", "the hit", 3, "s1", 12)
        client = await _client([small, big, hit])
        settings = _settings(context_token_budget=200)
        expansion = await ContextExpander(client, settings).expand(_hits(hit), "req-1")
        assert expansion.added == []  # 'big' does not fit, so 'small' would leave a gap

    @pytest.mark.asyncio
    async def test_chunks_without_neighbour_links_pass_through_in_rank_order(self) -> None:
        expansion = await _expand(_hits(_LEGACY, _S1[0]), context_max_neighbours=1)
        assert [e.chunk.chunk_id for e in expansion.chunks] == _ids(_LEGACY, _S1[0])
        assert expansion.chunks[0].chunk.text == _LEGACY.text
        assert expansion.members == [_ids(_LEGACY), _ids(_S1[0], _S1[1])]

    @pytest.mark.asyncio
    async def test_zero_neighbours_is_off_and_skips_qdrant(self) -> None:
        hits = _hits(_S1[2])
        expansion = await ContextExpander(
            _FailingClient(), _settings(context_max_neighbours=0)
        ).expand(hits, "req-1")
        assert expansion.chunks == hits and expansion.added == []

    @pytest.mark.asyncio
    async def test_qdrant_failure_keeps_the_hits_and_warns(self, caplog) -> None:
        hits = _hits(_S1[2])
        with caplog.at_level(logging.WARNING):
            expansion = await ContextExpander(_FailingClient(), _settings()).expand(hits, "r")
        assert expansion.chunks == hits
        assert "Context expansion skipped" in caplog.text


class _FailingClient:
    async def scroll(self, *args, **kwargs):
        raise ResponseHandlingException(ConnectionError("qdrant down"))
