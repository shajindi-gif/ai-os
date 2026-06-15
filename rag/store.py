"""Knowledge base with dedup, Qdrant, and in-memory fallback."""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from config import settings
from rag.embed import embed

logger = logging.getLogger(__name__)

_qdrant: QdrantClient | None = None
_collection_ready = False
_local_fallback: list[dict[str, Any]] = []
_known_fingerprints: set[str] = set()


def _get_qdrant() -> QdrantClient | None:
    global _qdrant
    if _qdrant is None:
        try:
            _qdrant = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                timeout=3,
            )
            _qdrant.get_collections()
        except Exception as exc:
            logger.warning("Qdrant unavailable, using in-memory fallback: %s", exc)
            _qdrant = None
    return _qdrant


def _ensure_collection() -> bool:
    global _collection_ready
    if _collection_ready:
        return True

    client = _get_qdrant()
    if client is None:
        return False

    try:
        collections = {c.name for c in client.get_collections().collections}
        if settings.qdrant_collection not in collections:
            client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=qmodels.VectorParams(
                    size=settings.embedding_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
        _collection_ready = True
        return True
    except Exception as exc:
        logger.warning("Failed to init Qdrant collection: %s", exc)
        return False


def embed_text(text: str) -> list[float]:
    return embed(text)


def memory_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _fingerprint_exists(fingerprint: str) -> bool:
    if fingerprint in _known_fingerprints:
        return True
    for item in _local_fallback:
        if item["payload"].get("fingerprint") == fingerprint:
            return True
    return False


def save_memory(
    text: str,
    metadata: dict[str, Any] | None = None,
    *,
    skip_if_exists: bool = True,
) -> str:
    """Persist text into vector store. Returns memory id."""
    fingerprint = memory_fingerprint(text)
    if skip_if_exists and _fingerprint_exists(fingerprint):
        logger.info("Skipping duplicate memory: %s", fingerprint)
        return fingerprint

    memory_id = str(uuid.uuid4())
    payload = {"text": text, "fingerprint": fingerprint, **(metadata or {})}
    vector = embed(text)
    _known_fingerprints.add(fingerprint)

    if _ensure_collection():
        client = _get_qdrant()
        assert client is not None
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                qmodels.PointStruct(
                    id=memory_id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
        logger.info("Saved memory to Qdrant: %s", memory_id[:8])
        return memory_id

    _local_fallback.append({"id": memory_id, "text": text, "vector": vector, "payload": payload})
    logger.info("Saved memory to local fallback: %s", memory_id[:8])
    return memory_id


def search_memory(
    query: str,
    top_k: int | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Semantic search over stored memories."""
    k = top_k or settings.rag_top_k
    query_vector = embed(query)

    if _ensure_collection():
        client = _get_qdrant()
        assert client is not None

        query_filter = None
        if category:
            query_filter = qmodels.Filter(
                must=[qmodels.FieldCondition(key="category", match=qmodels.MatchValue(value=category))]
            )

        hits = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vector,
            limit=k,
            with_payload=True,
            query_filter=query_filter,
        )
        return [
            {
                "id": str(hit.id),
                "score": hit.score,
                "text": hit.payload.get("text", "") if hit.payload else "",
                "metadata": {
                    key: value
                    for key, value in (hit.payload or {}).items()
                    if key not in {"text", "fingerprint"}
                },
            }
            for hit in hits.points
        ]

    if not _local_fallback:
        return []

    def cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        return dot / (norm_a * norm_b + 1e-9)

    filtered = _local_fallback
    if category:
        filtered = [item for item in _local_fallback if item["payload"].get("category") == category]

    ranked = sorted(
        filtered,
        key=lambda item: cosine(query_vector, item["vector"]),
        reverse=True,
    )[:k]
    return [
        {
            "id": item["id"],
            "score": cosine(query_vector, item["vector"]),
            "text": item["text"],
            "metadata": {
                k: v for k, v in item["payload"].items() if k not in {"text", "fingerprint"}
            },
        }
        for item in ranked
    ]


def format_memories_for_prompt(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return "No relevant memories found."
    lines = []
    for idx, mem in enumerate(memories, start=1):
        lines.append(f"[{idx}] (score={mem.get('score', 0):.3f}) {mem['text']}")
    return "\n".join(lines)


def check_qdrant_health() -> dict[str, Any]:
    """Health probe for Qdrant connectivity."""
    client = _get_qdrant()
    if client is None:
        return {"status": "unavailable", "mode": "local_fallback"}
    try:
        collections = client.get_collections()
        return {
            "status": "ok",
            "collections": len(collections.collections),
            "mode": "qdrant",
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
