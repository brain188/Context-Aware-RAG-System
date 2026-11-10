"""Batch embedding of chunks with the configured model via sentence-transformers.

Runs on GPU if available, else CPU. Returns a new list of Chunk objects with
the embedding field populated. Model name and batch size come from Settings.

On load, the model's own input limit (max_seq_length) is checked against
EMBEDDING_MAX_TOKENS, the size the chunker cuts to: a model that reads less
would truncate every full-size chunk without an error.
"""

import time

import numpy as np
import torch
from app.config import Settings, get_logger, get_settings
from app.models import Chunk
from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

# Module-level model cache — loaded once per process
_model: SentenceTransformer | None = None


class EmbeddingLimitError(ValueError):
    """The embedding model reads fewer tokens than the chunks are sized for."""


def check_model_limit(model_max_tokens: int | None, settings: Settings) -> None:
    """Fail if the model would truncate chunks sized to EMBEDDING_MAX_TOKENS.

    Args:
        model_max_tokens: The model's max_seq_length (None if it declares none).

    Raises:
        EmbeddingLimitError: if the model's limit is below EMBEDDING_MAX_TOKENS.
    """
    if model_max_tokens is None:
        logger.warning(
            "Model '%s' declares no max_seq_length; cannot confirm it reads %d tokens.",
            settings.embedding_model,
            settings.embedding_max_tokens,
        )
        return
    if model_max_tokens < settings.embedding_max_tokens:
        raise EmbeddingLimitError(
            f"Model '{settings.embedding_model}' reads at most {model_max_tokens} tokens but "
            f"EMBEDDING_MAX_TOKENS is {settings.embedding_max_tokens}; chunks would be "
            f"truncated. Set EMBEDDING_MAX_TOKENS and CHUNK_MAX_TOKENS <= {model_max_tokens}."
        )


def _get_model() -> SentenceTransformer:
    """Load the embedding model once, check its input limit, and return it.

    Raises:
        EmbeddingLimitError: see check_model_limit.
    """
    global _model
    if _model is None:
        settings = get_settings()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading embedding model '%s' on %s.", settings.embedding_model, device)
        model = SentenceTransformer(settings.embedding_model, device=device)
        check_model_limit(model.max_seq_length, settings)
        _model = model
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed passages exactly as ingest does: no query instruction, L2-normalized.

    Returns:
        One row per text, in input order.
    """
    return _get_model().encode(
        texts,
        batch_size=get_settings().embedding_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


def embed_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Embed each chunk and return a new list with embeddings populated.

    This function is CPU/GPU-bound. Call it from a thread executor when used
    inside an async context so the event loop is not blocked.

    Args:
        chunks: Chunks to embed; text must be non-empty.

    Returns:
        New list of Chunk objects with embedding field populated (float list,
        L2-normalized). Order matches the input list exactly.

    Raises:
        EmbeddingLimitError: if the model reads fewer tokens than EMBEDDING_MAX_TOKENS.
    """
    if not chunks:
        return []

    start = time.perf_counter()
    vectors = embed_texts([c.text for c in chunks])
    elapsed = time.perf_counter() - start
    throughput = len(chunks) / elapsed if elapsed > 0 else float("inf")

    logger.info(
        "Embedded %d chunks: throughput=%.0f chunks/s elapsed_s=%.2f",
        len(chunks),
        throughput,
        elapsed,
    )

    return [
        Chunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            metadata=chunk.metadata,
            embedding=vector.tolist(),
        )
        for chunk, vector in zip(chunks, vectors)
    ]
