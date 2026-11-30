"""Check that the live index is what the configured embedder would write.

    python -m pipeline.verify_index              # check only; writes nothing
    python -m pipeline.verify_index --stamp      # also record the embedder if none is recorded
    python -m pipeline.verify_index --sample 32  # re-embed more chunks (default 16)

Checks, without reading any PDF:
- every stored chunk fits the model: at most EMBEDDING_MAX_TOKENS model tokens,
  counted with the embedding model's own tokenizer (longer text is truncated
  silently when embedded);
- the model itself reads EMBEDDING_MAX_TOKENS (its max_seq_length);
- the dense vectors were made by this model: a sample of stored chunks is
  re-embedded and compared with the stored vectors. Another model, or another
  version of the same one, does not reproduce them;
- the collection's recorded embedder matches the configuration.

The app refuses to start when the recorded embedder differs, but a collection
ingested before stamping existed records none, so the guard is off. Once the
sample reproduces, --stamp records the configured embedder and turns it on.

Loads the embedding model only. Exit codes: 0 ok, 1 a check failed, 2 setup or Qdrant error.
"""

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.config import Settings, get_logger, get_settings
from app.services.index_version import EMBEDDER_STAMP_FIELDS, embedder_stamp, stamp_problems
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from pipeline.chunker import model_token_counts
from pipeline.embedder import EmbeddingLimitError, embed_texts
from pipeline.vector_store import CollectionSchemaError, get_client, resolve_collection

logger = get_logger(__name__)

# Re-embedding the same text with the same model differs only by float noise (~1e-6, a bit
# more between CPU and GPU); vectors from a different model are not comparable at all.
MIN_REPRODUCED_COSINE = 0.99
_SCROLL_BATCH = 256

Embed = Callable[[list[str]], Sequence[Sequence[float]]]
CountTokens = Callable[[list[str]], list[int]]


@dataclass
class VerifyReport:
    chunks: int = 0
    longest_tokens: int = 0
    over_limit: list = field(default_factory=list)  # point ids of chunks the model truncates
    sampled: int = 0
    min_cosine: float | None = None
    stamp: str = "missing"  # matches | missing | differs
    stamped: bool = False  # --stamp recorded the embedder in this run
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _evenly_spaced(items: list, k: int) -> list:
    n = len(items)
    return [items[i * n // k] for i in range(min(k, n))]


def verify_index(
    client: QdrantClient,
    settings: Settings,
    embed: Embed,
    count_tokens: CountTokens,
    sample: int = 16,
    stamp: bool = False,
) -> VerifyReport:
    """Run every check; with *stamp*, record the embedder if all pass and none is recorded.

    Args:
        embed: Embeds passages as ingest does (no query instruction).
        count_tokens: Model-token length of each text, including special tokens.

    Raises:
        CollectionSchemaError: if the collection is missing or has no dense vector.
        EmbeddingLimitError: from *embed*, if the model reads fewer tokens than configured.
        UnexpectedResponse, ResponseHandlingException: if Qdrant fails.
    """
    name = resolve_collection(client, settings.qdrant_collection)  # the build behind the alias
    dense_name = settings.qdrant_dense_vector_name
    if not client.collection_exists(name):
        raise CollectionSchemaError(f"Collection '{name}' does not exist; ingest a book first.")
    info = client.get_collection(name)
    vectors = info.config.params.vectors
    if not isinstance(vectors, dict) or dense_name not in vectors:
        raise CollectionSchemaError(f"Collection '{name}' has no dense vector '{dense_name}'.")

    report = VerifyReport()
    if vectors[dense_name].size != settings.embedding_dimension:
        report.problems.append(
            f"dense vectors are {vectors[dense_name].size}-d but EMBEDDING_DIMENSION is "
            f"{settings.embedding_dimension}"
        )

    ids: list = []
    offset = None
    limit = settings.embedding_max_tokens
    while True:
        points, offset = client.scroll(
            name, limit=_SCROLL_BATCH, offset=offset, with_payload=["text"], with_vectors=False
        )
        texts = [(p.payload or {}).get("text", "") for p in points]
        for point, count in zip(points, count_tokens(texts) if texts else []):
            report.longest_tokens = max(report.longest_tokens, count)
            if count > limit:
                report.over_limit.append(point.id)
        ids += [p.id for p in points]
        if offset is None:
            break
    report.chunks = len(ids)
    if report.over_limit:
        report.problems.append(
            f"{len(report.over_limit)} chunk(s) exceed EMBEDDING_MAX_TOKENS={limit} (longest "
            f"{report.longest_tokens}); the model embedded a truncated version. Re-ingest them."
        )

    if not ids:
        report.problems.append("the collection holds no chunks to verify")
    elif sample > 0:
        stored = client.retrieve(
            name, _evenly_spaced(ids, sample), with_payload=["text"], with_vectors=[dense_name]
        )
        texts = [(p.payload or {}).get("text", "") for p in stored]
        fresh = embed(texts)
        cosines = [
            _cosine(p.vector[dense_name], list(v))
            for p, v in zip(stored, fresh)
            if isinstance(p.vector, dict) and dense_name in p.vector
        ]
        report.sampled = len(cosines)
        report.min_cosine = min(cosines) if cosines else None
        if report.min_cosine is None:
            report.problems.append("the sampled chunks have no stored dense vectors")
        elif report.min_cosine < MIN_REPRODUCED_COSINE:
            report.problems.append(
                f"stored vectors do not reproduce with {settings.embedding_model} (lowest "
                f"cosine {report.min_cosine:.4f} < {MIN_REPRODUCED_COSINE}); the index was "
                "embedded with another model or version. Re-ingest every book."
            )

    recorded = info.config.metadata or {}
    if not any(f in recorded for f in EMBEDDER_STAMP_FIELDS):
        report.stamp = "missing"
    else:
        differences = stamp_problems(recorded, settings)
        report.stamp = "differs" if differences else "matches"
        report.problems += differences

    if stamp and report.stamp == "missing" and report.ok and report.sampled:
        client.update_collection(name, metadata={**recorded, **embedder_stamp(settings)})
        report.stamp, report.stamped = "matches", True
        logger.info("Recorded embedder %s on '%s'.", embedder_stamp(settings), name)
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Check stored chunks and vectors against the configured embedding model."
    )
    parser.add_argument("--sample", type=int, default=16, help="chunks to re-embed (default 16)")
    parser.add_argument(
        "--stamp",
        action="store_true",
        help="record the embedder on a collection that has none, once every check passes",
    )
    args = parser.parse_args()
    settings = get_settings()
    try:
        report = verify_index(
            get_client(settings),
            settings,
            embed_texts,
            model_token_counts,
            sample=args.sample,
            stamp=args.stamp,
        )
    except (CollectionSchemaError, EmbeddingLimitError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1 if isinstance(exc, EmbeddingLimitError) else 2)
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        print(f"Error: Qdrant failed: {exc}", file=sys.stderr)
        sys.exit(2)

    print(f"Index '{settings.qdrant_collection}', embedder {settings.embedding_model}:")
    print(
        f"  chunks: {report.chunks}, longest {report.longest_tokens} model tokens "
        f"(limit {settings.embedding_max_tokens}), {len(report.over_limit)} over"
    )
    if report.min_cosine is not None:
        print(
            f"  re-embedded {report.sampled} chunk(s): lowest cosine to the stored vector "
            f"{report.min_cosine:.6f} (need >= {MIN_REPRODUCED_COSINE})"
        )
    stamp_line = {
        "matches": "recorded embedder matches the configuration",
        "differs": "recorded embedder DIFFERS from the configuration",
        "missing": "no embedder recorded: the startup guard is off (re-run with --stamp)",
    }[report.stamp]
    print(f"  {stamp_line}{' (recorded now)' if report.stamped else ''}")
    for problem in report.problems:
        print(f"  FAIL: {problem}")
    print("OK" if report.ok else "FAILED")
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    _cli()
