"""Application configuration and shared logging factory.

All runtime configuration lives in Settings. Call get_settings() to access it
(singleton via lru_cache). Call get_logger(name) at module level to obtain a
structured, request-id-aware logger for any module.
"""

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root, resolved from this file so config loads regardless of working directory.
_ROOT = Path(__file__).resolve().parent.parent

# LLM provider and reasoning-depth names; app.llm.base re-exports them as Provider / ThinkingLevel.
LLMProviderName = Literal["gemini", "groq", "anthropic", "ollama"]
ThinkingLevelName = Literal["minimal", "low", "medium", "high"]


def normalize_database_url(url: str) -> str:
    """Give a plain Postgres URL the async driver the app uses (asyncpg).

    Hosting providers hand out postgres:// or postgresql:// URLs; SQLAlchemy reads
    both as the sync psycopg2 driver, which the async engine cannot use.
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


class Settings(BaseSettings):
    """All application configuration, loaded from environment variables.

    Required fields (no default) raise ValidationError at first get_settings()
    call when missing — startup fails loud, never mid-request.
    """

    model_config = SettingsConfigDict(
        # infra/.env is the canonical location; a root .env overrides it for local runs.
        env_file=(_ROOT / "infra" / ".env", _ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- App ---
    environment: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Vector store (Qdrant) ---
    qdrant_url: str = "http://localhost:6333"
    # What the app queries: an alias pointing at the live index build (chunks_v1,
    # chunks_v2, ...), so a rebuild is promoted by moving the alias. A plain collection
    # name still works, unversioned; `python -m pipeline.index_registry adopt` versions it.
    qdrant_collection: str = "chunks_active"
    # Index builds are collections named <prefix><N> (pipeline/index_registry.py).
    qdrant_collection_prefix: str = "chunks_v"
    qdrant_api_key: str | None = None
    # Client default is 5s — too tight for collection creation on a cold server
    # and for large upsert batches.
    qdrant_timeout_seconds: int = 60
    # Points per upsert request. Each point is ~20 KB (768 floats as JSON + text), so
    # small batches keep each request well inside the timeout on a slow uplink.
    qdrant_upsert_batch_size: int = 16
    # Named vectors in the collection; pipeline writes and app queries both.
    # Changing either requires recreating the collection and re-ingesting.
    qdrant_dense_vector_name: str = "dense"
    qdrant_sparse_vector_name: str = "bm25"

    # --- Embedding model ---
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_batch_size: int = 32
    # Must match embedding_model's output width: bge-base=768, bge-large=1024.
    # A mismatch is silent until Qdrant rejects the upsert.
    embedding_dimension: int = 768
    # Longest input the model reads, in its own tokens including [CLS]/[SEP];
    # anything longer is silently truncated (512 for all bge v1.5 models).
    embedding_max_tokens: int = 512
    # bge v1.5 models retrieve better when queries (not passages) carry this prefix.
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "

    # --- Reranker model ---
    reranker_model: str = "BAAI/bge-reranker-base"
    rerank_batch_size: int = 16

    # --- LLM (roles: generation = answers, fast = rewrite/grade, judge = eval) ---
    # Primary provider for generation and fast. Its API key is required at startup.
    llm_provider: LLMProviderName = "gemini"
    llm_generation_model: str = "gemini-3.8-flash"
    llm_fast_model: str = "gemini-3.5-flash-lite"
    # Reasoning depth per role (Gemini thinking_level / Groq reasoning_effort /
    # Claude effort); None = model default.
    llm_generation_thinking: ThinkingLevelName | None = "low"
    llm_fast_thinking: ThinkingLevelName | None = "minimal"
    # Judge: a different model family than the generator reduces self-preference bias.
    # None = the primary provider. Its key is checked only when an eval uses --judge.
    llm_judge_provider: LLMProviderName | None = "groq"
    llm_judge_model: str = "openai/gpt-oss-120b"
    llm_judge_thinking: ThinkingLevelName | None = "low"
    # Used by generation and fast when the primary is still failing after retries
    # (429, timeouts, 5xx). None = no fallback.
    llm_fallback_provider: LLMProviderName | None = None
    llm_fallback_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    anthropic_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    # Private mode: a query sent with "private": true runs every LLM call (answer, grading,
    # rewrites) on this local Ollama model, so no question or excerpt reaches a cloud LLM.
    # Unset = private mode off. OLLAMA_FAST_MODEL defaults to the same model.
    ollama_generation_model: str | None = None
    ollama_fast_model: str | None = None
    llm_max_tokens: int = 2048
    # None = the provider's default (recommended: Gemini 3 and Claude 5 models expect it).
    llm_temperature: float | None = None
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2  # retries per call on 429/timeouts/5xx, with backoff
    # Client-side limits per model of the primary provider (0 = off); match your quota.
    llm_rpm_limit: int = 10
    llm_tpm_limit: int = 250_000
    # The same, per model of any other provider (fallback, judge). Defaults: Groq free tier.
    llm_fallback_rpm_limit: int = 30
    llm_fallback_tpm_limit: int = 8_000
    # Short auxiliary calls (follow-up rewrite, retrieval grading).
    llm_rewrite_max_tokens: int = 200
    llm_grader_max_tokens: int = 300
    # Template set under app/prompts/templates/; bump to roll out (and evaluate) new prompts.
    # v2: grader rates each excerpt; adds the search-query rewrite used after "ambiguous".
    # v3: sources in delimited <source> blocks, document text declared data (TASKLIST 1.10).
    prompt_version: str = "v3"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379"
    redis_ttl_seconds: int = 3600  # conversation session expiry
    conversation_max_turns: int = 6  # prior turns kept for follow-up rewriting

    # --- Retrieval ---
    # Branches fused per query. dense / sparse run one branch alone, to measure what
    # each contributes (`run_eval --retrieval-only --set retrieval_mode=sparse`).
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    retrieval_top_k: int = 20
    # Reciprocal-rank-fusion constant; 60 is the value from the original RRF paper.
    rrf_k: int = 60
    rerank_top_k: int = 5
    # Top rerank score below which retrieval grades "none" without an LLM call.
    # bge-reranker scores are sigmoid relevance in [0, 1]. Short questions score
    # low even on the right chunk ("What is a migration?" got 0.0056), so the
    # floor only skips near-certain misses; the LLM grader decides the rest.
    # 0.005 measured on 40 hand labels: no false refusals, no false accepts
    # (0.05 refused one answerable question).
    grade_min_rerank_score: float = 0.005
    # Search-query rewrites + re-retrievals after an "ambiguous" grade (0 = off).
    # Each costs two fast-model calls (rewrite, grade).
    grader_max_retries: int = 1

    # --- Context expansion (small-to-big; services/context_expander.py) ---
    # After grading, each reranked chunk is widened with up to this many neighbouring
    # chunks per side from its own section, so derivations split across chunks reach the
    # model whole. 0 = off (the model sees exactly the reranked chunks).
    context_max_neighbours: int = 2
    # Upper bound on the answer prompt's excerpts, in estimated LLM tokens (characters / 4).
    # Neighbours are added nearest-first, best-ranked hit first, until it is reached; the
    # reranked chunks themselves always go in. Chunks average ~420 estimated tokens, so five
    # hits take ~2,100 and 4,000 leaves room for about four neighbours. Keep it within the
    # fallback model's LLM_FALLBACK_TPM_LIMIT (8,000 on Groq's free tier) with LLM_MAX_TOKENS.
    context_token_budget: int = 4000

    # --- Semantic cache ---
    semantic_cache_enabled: bool = True
    # Qdrant collection of cached question embeddings; answers live in Redis.
    semantic_cache_collection: str = "semantic_cache"
    # Cosine similarity of standalone-question embeddings for a cache *candidate*; the fast
    # model then confirms that one answer serves both questions (services/cache_matcher.py).
    # Similarity alone cannot separate paraphrases from near-identical different questions
    # (bge-base: "field-level" vs "form-level validation" = 0.97). Tune both with
    # `python -m evaluation.cache_threshold --verify`. Measured on 50 pairs with the check:
    # 0.80 → 68% of paraphrases hit, 0 of 25 near-identical different questions did
    # (similarity alone: 44% false hits at 0.80, and 0.97 needed for none, with 4% hits).
    semantic_cache_threshold: float = 0.80
    # At or above this, a candidate is a repeat and hits without the LLM check.
    semantic_cache_exact_threshold: float = 0.99
    semantic_cache_ttl_seconds: int = 86400
    semantic_cache_max_entries: int = 500  # per index version + filter scope

    # --- Guardrails ---
    input_min_chars: int = 3

    # --- Query log (JSONL, rotated) ---
    query_log_path: Path = _ROOT / "data" / "query_log.jsonl"
    query_log_max_bytes: int = 10_000_000
    query_log_backup_count: int = 5

    # --- Metadata store (PostgreSQL; app/db/, schema in migrations/) ---
    # SQLAlchemy async URL. A plain postgres:// or postgresql:// URL is read as asyncpg.
    # None = no metadata store: queries are logged to the JSONL file only.
    database_url: str | None = None
    database_pool_size: int = 5
    database_max_overflow: int = 5
    # Connect, statement and pool-checkout timeout. Query rows are written in the
    # background, so a slow or unreachable database delays log rows, never answers.
    database_timeout_seconds: float = 5.0
    # Query records waiting for the database writer; when it is full, new records are
    # dropped from the database (with a WARNING) and kept in the JSONL file only.
    query_log_db_queue_size: int = 1000

    # --- Grounding check (app/services/grounding_verifier.py) ---
    # Each cited sentence is checked against its cited sources after the answer streams:
    # "llm" (the fast LLM, one call per answer), "nli" (a local cross-encoder), or "off".
    grounding_verifier: Literal["llm", "nli", "off"] = "llm"
    # More unsupported sentences than this share turns an answer low_confidence.
    grounding_max_unsupported_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    grounding_nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    grounding_nli_entailment_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    grounding_nli_partial_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    llm_verifier_max_tokens: int = 800

    # --- Feedback (POST /api/feedback; stored in Postgres next to query_logs) ---
    # The query row is written in the background just after the answer. Feedback that
    # arrives first waits this long for it before the request id is called unknown.
    feedback_query_wait_seconds: float = 3.0

    # --- Page images (GET /api/pages: a cited page rendered as PNG) ---
    page_cache_dir: Path = _ROOT / "data" / "page_cache"
    page_cache_max_mb: int = 512  # oldest images are deleted past this
    page_render_default_dpi: int = 110

    # --- Security (app/security/) ---
    # Named API keys as "name:sha256hex,...", made with `python -m app.security.auth new-key
    # NAME`. Clients send the key in X-API-Key. Empty = no auth (refused in prod).
    api_keys: str = ""
    rate_limit_enabled: bool = True
    # Per key: queries and uploads (LLM calls, hours of CPU) ...
    rate_limit_query_per_minute: int = Field(default=20, ge=1)
    rate_limit_query_burst: int = Field(default=5, ge=1)
    # ... and every other route (library, pages, jobs, feedback).
    rate_limit_per_minute: int = Field(default=300, ge=1)
    rate_limit_burst: int = Field(default=60, ge=1)

    # --- API runtime ---
    warm_models_on_startup: bool = True
    health_timeout_seconds: float = 5.0

    # --- Ingest jobs (POST /api/ingest -> Redis queue -> pipeline/worker.py) ---
    # Uploaded PDFs, stored as <sha256>.pdf. The API writes here and the worker reads, so
    # in Docker both mount the same volume.
    ingest_upload_dir: Path = _ROOT / "data" / "uploads"
    ingest_max_upload_mb: int = 300
    # arq queue the API enqueues on and the worker consumes.
    ingest_queue_name: str = "rag:ingest:queue"
    # How long a job's status stays readable at GET /api/jobs/{id}.
    ingest_job_ttl_seconds: int = 7 * 86400
    # One attempt's limit: embedding a 1,000-page book on a laptop CPU takes about an hour.
    ingest_job_timeout_seconds: int = 4 * 3600
    # Attempts per job; only failures to reach Qdrant are retried, a bad PDF fails at once.
    ingest_max_tries: int = 3

    # --- arXiv papers (pipeline/sources/arxiv_source.py) ---
    arxiv_api_url: str = "https://export.arxiv.org/api/query"
    arxiv_oai_url: str = "https://oaipmh.arxiv.org/oai"  # only for a paper's license
    # arXiv asks for at most one request every 3 seconds, on a single connection.
    arxiv_request_interval_seconds: float = 3.0
    arxiv_timeout_seconds: float = 60.0
    arxiv_page_size: int = 200  # results per search request
    # Library papers: <arxiv id>v<N>.pdf next to <arxiv id>v<N>.json (its metadata).
    arxiv_papers_dir: Path = _ROOT / "data" / "papers"
    # A sync without --since looks back this many days. arXiv announces papers a day or
    # two after submission, so overlapping windows catch late ones; re-fetches are deduped.
    arxiv_sync_days: int = 3

    # --- Chunking (counted with the embedding model's tokenizer) ---
    chunk_min_tokens: int = 100
    chunk_max_tokens: int = 512  # includes [CLS]/[SEP]; must be <= embedding_max_tokens
    chunk_overlap_tokens: int = 50

    # --- BM25 sparse vectors (term-frequency half; Qdrant applies IDF at query time) ---
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    # Typical chunk length in words, for BM25 length normalization.
    bm25_avg_doc_length: float = 256.0

    @field_validator("api_keys", mode="after")
    @classmethod
    def _api_keys_well_formed(cls, v: str) -> str:
        """Fail at startup on a malformed API_KEYS, not on the first request."""
        from app.security.auth import parse_api_keys  # no app imports there: no cycle

        parse_api_keys(v)
        return v

    @field_validator("qdrant_api_key", mode="after")
    @classmethod
    def _blank_api_key_is_none(cls, v: str | None) -> str | None:
        """Treat a blank QDRANT_API_KEY as absent.

        An empty string is truthy enough for QdrantClient to send an auth
        header and warn about insecure transport; local Qdrant wants no key.
        """
        return v or None

    @field_validator("database_url", mode="before")
    @classmethod
    def _async_database_url(cls, v: object) -> object:
        """Blank means no database; plain Postgres URLs get the asyncpg driver."""
        if v is None or v == "":
            return None
        if isinstance(v, str):
            return normalize_database_url(v)
        return v

    @field_validator(
        "gemini_api_key",
        "groq_api_key",
        "anthropic_api_key",
        "llm_judge_provider",
        "llm_fallback_provider",
        "llm_temperature",
        "llm_generation_thinking",
        "llm_fast_thinking",
        "llm_judge_thinking",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        """Treat blank optional values in .env (`KEY=`) as unset."""
        return None if v == "" else v

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _blank_provider_is_default(cls, v: object) -> object:
        """A blank LLM_PROVIDER means the default provider."""
        return "gemini" if v == "" else v

    @model_validator(mode="after")
    def _llm_providers_have_keys(self) -> "Settings":
        """Fail at startup, not on the first query, if the primary or fallback lacks its key."""
        keys = {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "anthropic": self.anthropic_api_key,
        }
        for setting, provider in (
            ("LLM_PROVIDER", self.llm_provider),
            ("LLM_FALLBACK_PROVIDER", self.llm_fallback_provider),
        ):
            if provider in keys and not keys[provider]:
                raise ValueError(
                    f"{setting}={provider} needs {provider.upper()}_API_KEY; set it in infra/.env"
                )
        return self

    @model_validator(mode="after")
    def _context_limits_not_negative(self) -> "Settings":
        for name in ("context_max_neighbours", "context_token_budget"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name.upper()} must be >= 0 (0 turns expansion off)")
        return self

    @model_validator(mode="after")
    def _chunks_fit_embedding_model(self) -> "Settings":
        """Reject chunk sizes the embedding model would silently truncate."""
        if self.chunk_max_tokens > self.embedding_max_tokens:
            raise ValueError(
                f"CHUNK_MAX_TOKENS ({self.chunk_max_tokens}) exceeds EMBEDDING_MAX_TOKENS "
                f"({self.embedding_max_tokens}); longer chunks would be truncated when embedded"
            )
        return self


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s " "request_id=%(request_id)s %(message)s"


class _RequestIdFilter(logging.Filter):
    """Inject request_id into every log record, defaulting to '-' when absent."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = "-"
        return True


def get_logger(name: str) -> logging.Logger:
    """Return a structured logger for *name*.

    Reads LOG_LEVEL directly from the environment so it works before
    get_settings() has been called (avoids bootstrapping issues at import time).
    Every module should call this once at module level:
        logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler.addFilter(_RequestIdFilter())
        logger.addHandler(handler)
        logger.propagate = False
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Settings accessor
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance, validated once from the environment.

    Raises:
        pydantic.ValidationError: if any required environment variable is missing.
    """
    return Settings()
