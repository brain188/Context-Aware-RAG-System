"""Build every runtime service once at startup and hand them to routes.

main.py's lifespan calls build_services(); routes get the container through
get_services(). Tests construct Services directly with fakes.
"""

import asyncio
from dataclasses import dataclass

from arq.connections import ArqRedis
from fastapi import Request
from qdrant_client import AsyncQdrantClient
from rag_core.jobs import IngestJobStore, deserialize_job, serialize_job
from redis.asyncio import Redis

from app.config import Settings, get_logger
from app.db.engine import Database, create_database
from app.db.repositories import QueryLogRepository, SourceRepository
from app.llm import LLMFactory
from app.retrieval.grader import RetrievalGrader
from app.retrieval.query_rewriter import SearchQueryRewriter
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_embedder import QueryEmbedder, SentenceTransformerQueryEmbedder
from app.retrieval.reranker import CrossEncoderScorer, PairScorer, Reranker
from app.retrieval.sparse_encoder import BM25SparseEncoder
from app.services.cache_matcher import CacheMatcher
from app.services.conversation import ConversationStore, QueryRewriter
from app.services.generator import AnswerGenerator
from app.services.index_version import IndexVersionProvider
from app.services.ingest_queue import IngestQueue
from app.services.library import LibraryCatalog
from app.services.query_logger import (
    DatabaseQueryLog,
    FanoutQueryLog,
    JsonlQueryLog,
    QueryLogSink,
)
from app.services.rag_pipeline import RagPipeline
from app.services.context_expander import ContextExpander
from app.services.retrieval_stage import RetrievalStage
from app.services.semantic_cache import SemanticCache
from app.services.uploads import LocalUploadStore

logger = get_logger(__name__)


@dataclass
class Services:
    """Everything routes need; owned by the app for its whole lifetime."""

    settings: Settings
    qdrant: AsyncQdrantClient
    redis: Redis
    embedder: QueryEmbedder
    scorer: PairScorer
    pipeline: RagPipeline
    catalog: LibraryCatalog
    cache: SemanticCache
    ingest_queue: IngestQueue
    query_log: QueryLogSink
    llms: LLMFactory | None = None  # owns the LLM clients; tests inject fakes instead
    database: Database | None = None  # metadata store; None when DATABASE_URL is unset

    async def aclose(self) -> None:
        """Release network clients and flush the query log."""
        await self.qdrant.close()
        await self.redis.aclose()
        if self.llms is not None:
            await self.llms.aclose()
        # The query log first: it saves its queued rows through the database.
        await self.query_log.aclose()
        if self.database is not None:
            await self.database.aclose()


def build_services(settings: Settings, query_log: QueryLogSink | None = None) -> Services:
    """Wire the production services from settings (no network calls yet).

    *query_log* replaces the default query log, which writes to the JSONL file and, when
    DATABASE_URL is set, to Postgres (the eval harness passes its own, so eval runs never
    land in the production query table).
    """
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout_seconds,
    )
    redis = Redis.from_url(settings.redis_url, decode_responses=False)
    llms = LLMFactory(settings)
    generation_llm, fast_llm = llms.get("generation"), llms.get("fast")
    embedder = SentenceTransformerQueryEmbedder(settings)
    scorer = CrossEncoderScorer(settings)

    catalog = LibraryCatalog(qdrant, settings)
    cache = SemanticCache(qdrant, redis, settings, CacheMatcher(fast_llm, settings))
    database = create_database(settings)
    if query_log is None:
        query_log = JsonlQueryLog(settings)
        if database is not None:
            db_log = DatabaseQueryLog(QueryLogRepository(database.sessions), settings)
            query_log = FanoutQueryLog(query_log, db_log)
    retrieval = RetrievalStage(
        HybridRetriever(qdrant, embedder, BM25SparseEncoder(settings), settings),
        Reranker(scorer, settings),
        RetrievalGrader(fast_llm, settings),
        SearchQueryRewriter(fast_llm, settings),
        max_rewrites=settings.grader_max_retries,
    )
    pipeline = RagPipeline(
        settings=settings,
        embedder=embedder,
        retrieval=retrieval,
        generator=AnswerGenerator(generation_llm, settings),
        rewriter=QueryRewriter(fast_llm, settings),
        conversations=ConversationStore(redis, settings),
        cache=cache,
        index_versions=IndexVersionProvider(qdrant, settings, redis),
        catalog=catalog,
        query_log=query_log,
        llm_model=generation_llm.model,
        expander=ContextExpander(qdrant, settings),
    )

    return Services(
        settings=settings,
        qdrant=qdrant,
        redis=redis,
        embedder=embedder,
        scorer=scorer,
        pipeline=pipeline,
        catalog=catalog,
        cache=cache,
        ingest_queue=build_ingest_queue(settings, redis, catalog, database),
        query_log=query_log,
        llms=llms,
        database=database,
    )


def build_ingest_queue(
    settings: Settings, redis: Redis, catalog: LibraryCatalog, database: Database | None
) -> IngestQueue:
    """The ingest queue, sharing the app's Redis connection pool for the arq client."""
    queue = ArqRedis(
        redis.connection_pool,
        job_serializer=serialize_job,
        job_deserializer=deserialize_job,
        default_queue_name=settings.ingest_queue_name,
    )
    return IngestQueue(
        uploads=LocalUploadStore(settings.ingest_upload_dir, settings.ingest_max_upload_mb << 20),
        jobs=IngestJobStore(redis, settings.ingest_job_ttl_seconds),
        queue=queue,
        catalog=catalog,
        settings=settings,
        sources=SourceRepository(database.sessions) if database is not None else None,
    )


async def warm_models(services: Services) -> None:
    """Load the embedding and reranker models now, so the first query is not slow."""
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, services.embedder.embed_query, "warm up")
    await loop.run_in_executor(None, services.scorer.score, [("warm up", "warm up")])
    logger.info("Models warmed up.")


def get_services(request: Request) -> Services:
    """FastAPI dependency: the container created at startup."""
    return request.app.state.services
