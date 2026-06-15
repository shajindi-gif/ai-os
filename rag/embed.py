"""Embedding layer with LRU cache and retry."""

from __future__ import annotations

import logging
from functools import lru_cache

from config import settings
from utils.openai_client import get_openai_client
from utils.retry import retry_call

logger = logging.getLogger(__name__)


@lru_cache(maxsize=settings.embedding_cache_size)
def _embed_cached(text: str) -> tuple[float, ...]:
    def _call():
        response = get_openai_client().embeddings.create(
            model=settings.embedding_model,
            input=text,
        )
        return tuple(response.data[0].embedding)

    return retry_call(
        _call,
        max_attempts=settings.openai_max_retries,
        label="embedding",
    )


def embed(text: str) -> list[float]:
    return list(_embed_cached(text))


def clear_embedding_cache() -> None:
    _embed_cached.cache_clear()
    logger.info("Embedding cache cleared")
