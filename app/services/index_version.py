"""Identify the state of the index, so cached answers never outlive it.

QDRANT_COLLECTION is normally an alias that pipeline/index_registry.py points at
one index build (chunks_v1, chunks_v2, ...). The version combines the build the
alias points at, a fingerprint of every setting that shapes vectors or answers,
and the build's exact point count (which changes when a book is added, removed
or re-ingested into it). Promoting or rolling back a build therefore changes
the version at once, and cached answers from the other build stop matching.

The pipeline also stamps the collection with the embedder that wrote it
(Qdrant collection metadata); the app refuses to start if its own query
embedder differs, because mismatched vectors fail silently with bad results.
It stamps the BM25 tokenizer and settings too; a mismatch there only degrades
keyword search, so the app warns and `python -m pipeline.reindex_sparse` fixes it.
The chunking stamp is for the pipeline: it refuses to add chunks cut another way.

Collection-level calls (info, metadata) go to the build itself, resolved from
the alias; point queries go through the alias, which Qdrant redirects.
"""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient
from rag_core.jobs import INDEX_EPOCH_KEY
from redis.asyncio import Redis
from redis.exceptions import RedisError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import Settings, get_logger
from app.models import CHUNK_SCHEMA_VERSION
from app.retrieval.errors import VectorStoreError
from app.retrieval.sparse_encoder import SPARSE_ENCODER_VERSION

logger = get_logger(__name__)

# Settings that must be identical on the document side (ingest) and the query side.
# The query instruction is deliberately absent: it is query-only and needs no re-ingest.
EMBEDDER_STAMP_FIELDS = ("embedding_model", "embedding_dimension")
# The document side of keyword search: the tokenizer version and the BM25 TF settings.
SPARSE_STAMP_KEY = "sparse_encoder"
SPARSE_STAMP_FIELDS = ("bm25_k1", "bm25_b", "bm25_avg_doc_length")
# Collections written before the tokenizer was stamped used the first one.
LEGACY_SPARSE_ENCODER = "bm25-v1"
# How chunks were cut: one index holds chunks of one kind only.
CHUNKING_STAMP_FIELDS = ("chunk_min_tokens", "chunk_max_tokens", "chunk_overlap_tokens")
CHUNK_SCHEMA_KEY = "chunk_schema_version"
# The build record's list of documents ({title, source_path, sha256, source_id, ...}),
# written by pipeline/index_registry.py; the page renderer finds files through it.
BUILD_DOCUMENTS_KEY = "books"

_FINGERPRINT_FIELDS = (
    "qdrant_collection",
    "qdrant_dense_vector_name",
    "qdrant_sparse_vector_name",
    "embedding_model",
    "embedding_dimension",
    "embedding_query_instruction",
    "chunk_min_tokens",
    "chunk_max_tokens",
    "chunk_overlap_tokens",
    "bm25_k1",
    "bm25_b",
    "bm25_avg_doc_length",
    "retrieval_mode",
    "reranker_model",
    "rerank_top_k",
    "context_max_neighbours",
    "context_token_budget",
    "llm_provider",
    "llm_generation_model",
    "prompt_version",
)


class IndexMismatchError(RuntimeError):
    """The collection was embedded with a different model than the one configured."""


def embedder_stamp(settings: Settings) -> dict[str, Any]:
    """The collection metadata the pipeline records about the embedder it used."""
    return {field: getattr(settings, field) for field in EMBEDDER_STAMP_FIELDS}


def stamp_problems(recorded: dict[str, Any], settings: Settings) -> list[str]:
    """List every way the *recorded* stamp differs from the configured embedder."""
    return [
        f"index {field}={recorded[field]!r} but {field.upper()}={value!r}"
        for field, value in embedder_stamp(settings).items()
        if field in recorded and recorded[field] != value
    ]


def sparse_stamp(settings: Settings) -> dict[str, Any]:
    """The collection metadata recording how its BM25 sparse vectors were built."""
    return {
        SPARSE_STAMP_KEY: SPARSE_ENCODER_VERSION,
        **{field: getattr(settings, field) for field in SPARSE_STAMP_FIELDS},
    }


def chunking_stamp(settings: Settings) -> dict[str, Any]:
    """The collection metadata recording how its chunks were cut."""
    return {
        CHUNK_SCHEMA_KEY: CHUNK_SCHEMA_VERSION,
        **{field: getattr(settings, field) for field in CHUNKING_STAMP_FIELDS},
    }


def chunking_stamp_problems(recorded: dict[str, Any], settings: Settings) -> list[str]:
    """List every way the index's recorded chunking differs from what this code would write.

    Collections written before chunking was stamped record nothing and are not compared.
    """
    return [
        f"index {field}={recorded[field]!r} but this code writes {value!r}"
        for field, value in chunking_stamp(settings).items()
        if field in recorded and recorded[field] != value
    ]


def index_stamp(settings: Settings) -> dict[str, Any]:
    """Everything the pipeline records on a collection it writes."""
    return {**embedder_stamp(settings), **sparse_stamp(settings), **chunking_stamp(settings)}


async def resolve_collection(client: AsyncQdrantClient, name: str) -> str:
    """The collection *name* points at when it is an alias, else *name* itself."""
    aliases = (await client.get_aliases()).aliases
    return next((a.collection_name for a in aliases if a.alias_name == name), name)


def sparse_stamp_problems(recorded: dict[str, Any], settings: Settings) -> list[str]:
    """List every way the index's sparse vectors differ from what this code would write.

    A missing tokenizer version means the first one; missing BM25 settings are not compared.
    """
    version = recorded.get(SPARSE_STAMP_KEY, LEGACY_SPARSE_ENCODER)
    problems = []
    if version != SPARSE_ENCODER_VERSION:
        problems.append(f"index tokenizer {version!r} but the code's is {SPARSE_ENCODER_VERSION!r}")
    problems += [
        f"index {field}={recorded[field]!r} but {field.upper()}={getattr(settings, field)!r}"
        for field in SPARSE_STAMP_FIELDS
        if field in recorded and recorded[field] != getattr(settings, field)
    ]
    return problems


async def check_index_embedder(client: AsyncQdrantClient, settings: Settings) -> None:
    """Refuse to serve queries against an index built with another embedder.

    A missing collection (nothing ingested yet), an unstamped one (ingested
    before stamping existed), or an unreachable Qdrant only log a WARNING:
    health checks report those, and the first ingest stamps the collection.
    Keyword vectors built by another tokenizer or BM25 settings also only warn:
    the keyword side still matches most terms, and dense search is unaffected.

    Raises:
        IndexMismatchError: if the collection's recorded embedder differs.
    """
    alias = settings.qdrant_collection
    try:
        name = await resolve_collection(client, alias)
        if not await client.collection_exists(name):
            logger.warning("Collection '%s' does not exist yet; ingest a book first.", alias)
            return
        recorded = (await client.get_collection(name)).config.metadata or {}
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        logger.warning("Could not verify the index embedder of '%s': %s", alias, exc)
        return
    if name == alias:
        logger.info(
            "Collection '%s' is not versioned (no alias). `python -m pipeline.index_registry "
            "adopt %s` puts it behind one, so rebuilds can be promoted and rolled back.",
            name,
            name,
        )
    else:
        logger.info("Index: alias '%s' -> build '%s'.", alias, name)
    if "embedding_model" not in recorded:
        logger.warning(
            "Collection '%s' does not record its embedder, so it cannot be checked. Run "
            "`python -m pipeline.verify_index --stamp` (no re-ingest) to verify and record it.",
            name,
        )
        return
    problems = stamp_problems(recorded, settings)
    if problems:
        raise IndexMismatchError(
            f"Collection '{name}' was built with a different embedder: {'; '.join(problems)}. "
            "Fix the embedding settings, or re-ingest every book with the new model."
        )
    sparse_problems = sparse_stamp_problems(recorded, settings)
    if sparse_problems:
        logger.warning(
            "Keyword search in '%s' is out of date: %s. Run `python -m pipeline.reindex_sparse` "
            "(no re-embedding) before serving.",
            name,
            "; ".join(sparse_problems),
        )


def settings_fingerprint(settings: Settings) -> str:
    """Short stable hash of the settings (and tokenizer) that change what an answer would be."""
    values = {field: getattr(settings, field) for field in _FINGERPRINT_FIELDS}
    values[SPARSE_STAMP_KEY] = SPARSE_ENCODER_VERSION
    digest = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode())
    return digest.hexdigest()[:12]


@dataclass(frozen=True)
class IndexState:
    """Which build answers queries right now, and the version string keyed on it."""

    collection: str  # the build behind the alias (or the plain collection)
    version: str  # "<build>-<settings fingerprint>-<point count>"


class IndexVersionProvider:
    """Compute the current index version from settings + live collection state.

    With *redis*, the version also carries the ingest epoch the worker increments after
    every successful ingest, so a re-ingest that keeps the point count still changes it.
    """

    def __init__(
        self, client: AsyncQdrantClient, settings: Settings, redis: Redis | None = None
    ) -> None:
        self._client = client
        self._collection = settings.qdrant_collection
        self._fingerprint = settings_fingerprint(settings)
        self._redis = redis

    async def state(self) -> IndexState:
        """Resolve the alias, count its points and read the epoch concurrently.

        Raises:
            VectorStoreError: if Qdrant cannot be queried.
        """
        try:
            build, result, epoch = await asyncio.gather(
                resolve_collection(self._client, self._collection),
                self._client.count(self._collection, exact=True),
                self._epoch(),
            )
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            raise VectorStoreError(f"Could not read index version: {exc}") from exc
        return IndexState(build, f"{build}-{self._fingerprint}-{result.count}-e{epoch}")

    async def _epoch(self) -> int:
        """Ingests completed so far (0 without Redis, or while it is down: the cache, kept in
        Redis, is unusable then anyway)."""
        if self._redis is None:
            return 0
        try:
            return int(await self._redis.get(INDEX_EPOCH_KEY) or 0)
        except RedisError:
            return 0

    async def current(self) -> str:
        """The version string alone (see state()).

        Raises:
            VectorStoreError: if Qdrant cannot be queried.
        """
        return (await self.state()).version
