"""Qdrant collection schema and writes for the ingestion pipeline.

Each point carries two named vectors: a dense embedding for semantic search and
a BM25 sparse vector for keyword search (Qdrant applies IDF at query time).
The app's HybridRetriever queries both in one call, so the schema here is a
contract: vector names come from Settings and must match on both sides.

Functions here act on settings.qdrant_collection as a real collection (one index
build). Callers that start from the alias resolve it first: resolve_collection(),
or pipeline/index_registry.write_target() for ingest.
"""

from app.config import Settings, get_logger
from app.retrieval.sparse_encoder import BM25SparseEncoder
from app.services.index_version import (
    chunking_stamp_problems,
    embedder_stamp,
    index_stamp,
    sparse_stamp_problems,
    stamp_problems,
)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CollectionInfo,
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)
from rag_core.chunk import Chunk

logger = get_logger(__name__)

# Payload fields the app filters or facets on (keys must match ChunkMetadata).
_PAYLOAD_INDEXES = {
    "book": PayloadSchemaType.KEYWORD,
    "chapter": PayloadSchemaType.KEYWORD,
    "source_path": PayloadSchemaType.KEYWORD,
    "page_start": PayloadSchemaType.INTEGER,
    "page_end": PayloadSchemaType.INTEGER,
    # Neighbour lookups for context expansion: same section, nearby positions.
    "section_id": PayloadSchemaType.KEYWORD,
    "chunk_index": PayloadSchemaType.INTEGER,
    # Source filters (contract v2): books vs papers, one paper, date windows, latest N.
    "source_type": PayloadSchemaType.KEYWORD,
    "source_id": PayloadSchemaType.KEYWORD,
    "arxiv_id": PayloadSchemaType.KEYWORD,
    "categories": PayloadSchemaType.KEYWORD,
    "published_at": PayloadSchemaType.DATETIME,
}


class CollectionSchemaError(RuntimeError):
    """The existing collection was created with a schema this code cannot write to."""


def get_client(settings: Settings) -> QdrantClient:
    """Build a Qdrant client from settings."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout_seconds,
    )


def resolve_collection(client: QdrantClient, name: str) -> str:
    """The collection *name* points at when it is an alias, else *name* itself."""
    aliases = client.get_aliases().aliases
    return next((a.collection_name for a in aliases if a.alias_name == name), name)


def collection_schema(
    settings: Settings,
) -> tuple[dict[str, VectorParams], dict[str, SparseVectorParams]]:
    """Return (dense vectors config, sparse vectors config) for the chunk collection."""
    dense = {
        settings.qdrant_dense_vector_name: VectorParams(
            size=settings.embedding_dimension, distance=Distance.COSINE
        )
    }
    sparse = {settings.qdrant_sparse_vector_name: SparseVectorParams(modifier=Modifier.IDF)}
    return dense, sparse


def _schema_problems(info: CollectionInfo, settings: Settings) -> list[str]:
    """List every way *info* differs from collection_schema(settings)."""
    problems: list[str] = []
    dense_name = settings.qdrant_dense_vector_name
    sparse_name = settings.qdrant_sparse_vector_name

    vectors = info.config.params.vectors
    if not isinstance(vectors, dict) or dense_name not in vectors:
        problems.append(f"no dense vector named '{dense_name}'")
    elif vectors[dense_name].size != settings.embedding_dimension:
        problems.append(
            f"dense vector size {vectors[dense_name].size} != "
            f"EMBEDDING_DIMENSION {settings.embedding_dimension}"
        )

    sparse = info.config.params.sparse_vectors or {}
    if sparse_name not in sparse:
        problems.append(f"no sparse vector named '{sparse_name}'")
    elif sparse[sparse_name].modifier != Modifier.IDF:
        problems.append(f"sparse vector '{sparse_name}' lacks the IDF modifier")

    problems.extend(stamp_problems(info.config.metadata or {}, settings))
    return problems


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    """Create the collection if missing; otherwise verify its schema matches.

    New collections are stamped with the embedder and BM25 tokenizer that write
    them, which the app checks at startup. Either way, make sure the payload
    indexes exist (adding an index to an existing collection is safe and needs
    no re-ingest).

    Raises:
        CollectionSchemaError: if the existing collection has a different schema
            (e.g. created before sparse vectors were added), was written by a
            different embedding model, or holds keyword vectors from another
            tokenizer or BM25 settings (mixing them in one index skews scores), or
            holds chunks cut with other chunk sizes or another chunk schema version.
    """
    name = settings.qdrant_collection
    if not client.collection_exists(name):
        dense, sparse = collection_schema(settings)
        client.create_collection(
            collection_name=name,
            vectors_config=dense,
            sparse_vectors_config=sparse,
            metadata=index_stamp(settings),
        )
        logger.info("Created Qdrant collection '%s' (dense + bm25 sparse).", name)
    else:
        info = client.get_collection(name)
        problems = _schema_problems(info, settings)
        if problems:
            raise CollectionSchemaError(
                f"Collection '{name}' has an outdated schema: {'; '.join(problems)}. "
                f"Delete it (DELETE {settings.qdrant_url}/collections/{name}) and re-ingest "
                "all books."
            )
        if "embedding_model" not in (info.config.metadata or {}):
            # Created before stamping existed: its vectors passed the size check above,
            # so record the configured embedder as the one that wrote them.
            client.update_collection(name, metadata=embedder_stamp(settings))
            logger.warning(
                "Collection '%s' had no embedder stamp; recorded %s. Run "
                "`python -m pipeline.verify_index` to confirm its existing chunks were "
                "embedded with this model; if not, re-ingest every book.",
                name,
                embedder_stamp(settings),
            )
        sparse_problems = sparse_stamp_problems(info.config.metadata or {}, settings)
        if sparse_problems:
            raise CollectionSchemaError(
                f"Collection '{name}' has keyword vectors from another encoder: "
                f"{'; '.join(sparse_problems)}. Run `python -m pipeline.reindex_sparse` "
                "(no re-embedding), then ingest."
            )
        chunking_problems = chunking_stamp_problems(info.config.metadata or {}, settings)
        if chunking_problems:
            raise CollectionSchemaError(
                f"Collection '{name}' holds chunks cut another way: "
                f"{'; '.join(chunking_problems)}. Chunks of two kinds in one index would mix; "
                "build a new index version with every book instead: "
                "`python -m pipeline.index_registry build`."
            )
    _ensure_payload_indexes(client, name)


def _ensure_payload_indexes(client: QdrantClient, collection: str) -> None:
    """Index the payload fields the app filters and facets on.

    Filters work without indexes (slower), but facets — used to list books and
    chapters — require a keyword index on a Qdrant server.
    """
    existing = client.get_collection(collection).payload_schema or {}
    for field, schema in _PAYLOAD_INDEXES.items():
        if field not in existing:
            client.create_payload_index(collection, field_name=field, field_schema=schema)
            logger.info("Created payload index '%s' (%s) on '%s'.", field, schema, collection)


def delete_book_chunks(
    client: QdrantClient,
    source_path: str,
    book_title: str,
    settings: Settings,
    keep_ids: list[str] | None = None,
    arxiv_id: str | None = None,
) -> None:
    """Delete this document's points, except *keep_ids* (enables idempotent re-ingest).

    A book matches on its file *or* its title, so a book ingested earlier under
    another path spelling (e.g. relative before paths were made absolute) is
    replaced, not duplicated; papers are never matched by a book's title. A
    paper (*arxiv_id* given) matches on its arXiv id, so a new version replaces
    the old one. Ingest upserts the new chunks first and passes their ids here,
    so a failed upload leaves the previous version in place.
    """
    same_file = FieldCondition(key="source_path", match=MatchValue(value=source_path))
    keep = [HasIdCondition(has_id=keep_ids)] if keep_ids else []
    if arxiv_id is not None:
        selector = Filter(
            should=[same_file, FieldCondition(key="arxiv_id", match=MatchValue(value=arxiv_id))],
            must_not=keep or None,
        )
    else:
        selector = Filter(
            should=[same_file, FieldCondition(key="book", match=MatchValue(value=book_title))],
            must_not=[*keep, FieldCondition(key="source_type", match=MatchValue(value="paper"))],
        )
    client.delete(collection_name=settings.qdrant_collection, points_selector=selector)
    logger.info(
        "Cleared earlier chunks of '%s' (source_path='%s'%s).",
        book_title,
        source_path,
        f", arxiv_id={arxiv_id}" if arxiv_id else "",
    )


def build_points(
    chunks: list[Chunk], encoder: BM25SparseEncoder, settings: Settings
) -> list[PointStruct]:
    """Turn embedded chunks into points with dense + sparse vectors and full payload.

    Chunks without an embedding are skipped; a chunk with no word tokens gets
    no sparse vector (it can still be found semantically).
    """
    points: list[PointStruct] = []
    for chunk in chunks:
        if chunk.embedding is None:
            continue
        vectors: dict = {settings.qdrant_dense_vector_name: chunk.embedding}
        sparse = encoder.encode_document(chunk.text)
        if sparse.indices:
            vectors[settings.qdrant_sparse_vector_name] = sparse
        points.append(
            PointStruct(
                id=chunk.chunk_id,
                vector=vectors,
                # JSON mode: published_at as an RFC 3339 string, as the datetime index reads it.
                payload={**chunk.metadata.model_dump(mode="json"), "text": chunk.text},
            )
        )
    return points


def upsert_chunks(client: QdrantClient, chunks: list[Chunk], settings: Settings) -> list[str]:
    """Upsert embedded chunks in batches; return the ids of the points written.

    One request for a whole book is several MB and times out on a slow uplink to
    a hosted Qdrant, so points go up in small batches, each retried on failure.
    """
    points = build_points(chunks, BM25SparseEncoder(settings), settings)
    if not points:
        logger.warning("No points to upsert — all chunks are missing embeddings.")
        return []
    client.upload_points(
        collection_name=settings.qdrant_collection,
        points=points,
        batch_size=settings.qdrant_upsert_batch_size,
        max_retries=3,
        wait=True,
    )
    logger.info(
        "Upserted %d points into Qdrant collection '%s' (batches of %d).",
        len(points),
        settings.qdrant_collection,
        settings.qdrant_upsert_batch_size,
    )
    return [str(point.id) for point in points]
