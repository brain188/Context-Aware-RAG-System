"""Tests for pipeline/verify_index.py: the live index checked against the configured embedder.

Qdrant local mode with a fake embedder and token counter; no models or servers.
"""

import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.config import Settings
from app.services.index_version import embedder_stamp, sparse_stamp, stamp_problems
from pipeline.vector_store import CollectionSchemaError, collection_schema
from pipeline.verify_index import verify_index

_TEXTS = [f"chunk number {i} about gradient descent" + " step" * i for i in range(10)]


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-key",
        **{"embedding_dimension": 3, "embedding_max_tokens": 512, **overrides},
    )


def _model(text: str) -> list[float]:
    """The 'configured model': what ingest stored for *text*."""
    return [float(len(text)), 1.0, 2.0]


def _other_model(text: str) -> list[float]:
    """A different model: unrelated vectors for the same text."""
    return [1.0, -float(len(text)), 0.5]


def _embed_with(model):
    return lambda texts: [model(t) for t in texts]


def _words(texts: list[str]) -> list[int]:
    return [len(t.split()) + 2 for t in texts]  # +2 for [CLS]/[SEP]


def _index(settings: Settings, metadata: dict | None = None, texts=_TEXTS) -> QdrantClient:
    client = QdrantClient(location=":memory:")
    dense, sparse = collection_schema(settings)
    client.create_collection(
        settings.qdrant_collection,
        vectors_config=dense,
        sparse_vectors_config=sparse,
        metadata=metadata,
    )
    if texts:
        client.upsert(
            settings.qdrant_collection,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, t)),
                    vector={settings.qdrant_dense_vector_name: _model(t)},
                    payload={"text": t},
                )
                for t in texts
            ],
        )
    return client


def _metadata(client: QdrantClient, settings: Settings) -> dict:
    return client.get_collection(settings.qdrant_collection).config.metadata or {}


def _verify(client, settings, model=_model, count=_words, **kwargs):
    return verify_index(client, settings, _embed_with(model), count, **kwargs)


class TestVerifyIndex:
    def test_index_built_by_the_configured_model_passes(self) -> None:
        settings = _settings()
        report = _verify(_index(settings, embedder_stamp(settings)), settings, sample=4)
        assert report.ok, report.problems
        assert (report.chunks, report.sampled, report.stamp) == (10, 4, "matches")
        assert report.min_cosine == pytest.approx(1.0)
        assert report.longest_tokens == max(_words(_TEXTS))

    def test_vectors_from_another_model_fail(self) -> None:
        settings = _settings()
        report = _verify(_index(settings, embedder_stamp(settings)), settings, model=_other_model)
        assert not report.ok
        assert "do not reproduce" in report.problems[0]
        assert report.min_cosine < 0.99

    def test_chunk_over_the_model_limit_fails(self) -> None:
        settings = _settings(embedding_max_tokens=10, chunk_max_tokens=10)
        report = _verify(_index(settings, embedder_stamp(settings)), settings)
        long_ones = [t for t in _TEXTS if _words([t])[0] > 10]
        assert len(report.over_limit) == len(long_ones) > 0
        assert "exceed EMBEDDING_MAX_TOKENS=10" in report.problems[0]

    def test_recorded_embedder_that_differs_fails(self) -> None:
        settings = _settings()
        recorded = {**embedder_stamp(settings), "embedding_model": "BAAI/bge-large-en-v1.5"}
        report = _verify(_index(settings, recorded), settings)
        assert report.stamp == "differs"
        assert report.problems == stamp_problems(recorded, settings)

    def test_dimension_mismatch_fails(self) -> None:
        settings = _settings()
        client = _index(settings, embedder_stamp(settings))
        report = _verify(client, settings.model_copy(update={"embedding_dimension": 4}))
        assert any("3-d but EMBEDDING_DIMENSION is 4" in p for p in report.problems)

    def test_missing_collection_is_a_setup_error(self) -> None:
        with pytest.raises(CollectionSchemaError, match="does not exist"):
            _verify(QdrantClient(location=":memory:"), _settings())

    def test_empty_collection_fails_and_is_not_stamped(self) -> None:
        settings = _settings()
        client = _index(settings, texts=[])
        report = _verify(client, settings, stamp=True)
        assert not report.ok and not report.stamped
        assert _metadata(client, settings) == {}


class TestStamp:
    def test_unstamped_index_is_reported_and_left_alone_without_stamp(self) -> None:
        settings = _settings()
        client = _index(settings, sparse_stamp(settings))
        report = _verify(client, settings)
        assert report.ok and report.stamp == "missing" and not report.stamped
        assert "embedding_model" not in _metadata(client, settings)

    def test_stamp_records_the_embedder_and_keeps_other_metadata(self) -> None:
        settings = _settings()
        client = _index(settings, sparse_stamp(settings))
        report = _verify(client, settings, stamp=True)
        assert report.stamped and report.stamp == "matches"
        assert _metadata(client, settings) == {**sparse_stamp(settings), **embedder_stamp(settings)}

    def test_vectors_that_do_not_reproduce_are_never_stamped(self) -> None:
        settings = _settings()
        client = _index(settings, sparse_stamp(settings))
        report = _verify(client, settings, model=_other_model, stamp=True)
        assert not report.stamped
        assert "embedding_model" not in _metadata(client, settings)

    def test_stamp_needs_a_sample(self) -> None:
        settings = _settings()
        client = _index(settings)
        report = _verify(client, settings, sample=0, stamp=True)
        assert not report.stamped
