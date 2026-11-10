"""The embedding model must read every token the chunker sizes chunks to.

EMBEDDING_MAX_TOKENS is what the chunker cuts to; the model's max_seq_length is
what it actually reads. If the second is smaller, every full chunk is truncated
silently when embedded.
"""

import json
import logging

import pytest
from huggingface_hub import hf_hub_download

from app.config import Settings
from pipeline.embedder import EmbeddingLimitError, check_model_limit


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, gemini_api_key="test-key", **overrides)


class TestCheckModelLimit:
    def test_model_reading_fewer_tokens_than_chunks_is_refused(self) -> None:
        # e.g. all-MiniLM-L6-v2 reads 256 tokens; the chunker would still cut at 512.
        with pytest.raises(EmbeddingLimitError, match="reads at most 256 tokens"):
            check_model_limit(256, _settings(embedding_max_tokens=512))

    def test_model_reading_at_least_the_limit_passes(self) -> None:
        check_model_limit(512, _settings(embedding_max_tokens=512))
        check_model_limit(8192, _settings(embedding_max_tokens=512))

    def test_model_without_a_declared_limit_warns(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            check_model_limit(None, _settings())
        assert "declares no max_seq_length" in caplog.text


def test_default_model_reads_the_configured_token_limit() -> None:
    """The shipped EMBEDDING_MAX_TOKENS matches the default model's own config."""
    settings = _settings()
    config = json.loads(
        open(
            hf_hub_download(settings.embedding_model, "sentence_bert_config.json"),
            encoding="utf-8",
        ).read()
    )
    assert config["max_seq_length"] >= settings.embedding_max_tokens
    assert settings.chunk_max_tokens <= config["max_seq_length"]
