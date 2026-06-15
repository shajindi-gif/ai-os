"""Knowledge ingestion with idempotent seeding."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rag.store import memory_fingerprint, save_memory, search_memory

logger = logging.getLogger(__name__)

KnowledgeCategory = str  # "policy" | "finance" | "general"

_SEED_FINGERPRINTS: set[str] = set()


def store(text: str, category: KnowledgeCategory = "general", source: str = "manual") -> str:
    return save_memory(
        text,
        metadata={"category": category, "source": source},
        skip_if_exists=True,
    )


def search_knowledge(
    query: str,
    *,
    top_k: int = 5,
    category: KnowledgeCategory | None = None,
) -> list[dict[str, Any]]:
    return search_memory(query, top_k=top_k, category=category)


def ingest_text(text: str, category: KnowledgeCategory = "general", source: str = "ingest") -> str:
    return store(text, category=category, source=source)


def ingest_file(path: str | Path, category: KnowledgeCategory = "general") -> str:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Knowledge file not found: {path}")
    content = file_path.read_text(encoding="utf-8", errors="replace")
    return ingest_text(content, category=category, source=str(file_path))


def ingest_batch(documents: list[dict[str, str]]) -> list[str]:
    ids = []
    for doc in documents:
        doc_id = ingest_text(
            doc["text"],
            category=doc.get("category", "general"),
            source=doc.get("source", "batch"),
        )
        ids.append(doc_id)
    logger.info("Ingested %d documents", len(ids))
    return ids


SEED_DOCUMENTS = [
    {
        "category": "policy",
        "source": "seed",
        "text": (
            "上海市人工智能产业发展政策要点：支持大模型研发与应用落地，"
            "对符合条件的AI企业提供算力补贴、人才落户与研发加计扣除优惠。"
            "徐汇滨江、张江科学城为AI产业重点园区。"
        ),
    },
    {
        "category": "policy",
        "source": "seed",
        "text": (
            "张江科学城创业政策：高新技术企业认定后可享受15%企业所得税优惠，"
            "园区提供孵化器空间、产学研合作对接与专项资金申报辅导。"
        ),
    },
    {
        "category": "finance",
        "source": "seed",
        "text": (
            "A股科技板块投资框架：关注AI算力（GPU/光模块）、大模型应用、"
            "半导体设备国产化三条主线；结合政策催化与业绩兑现节奏做轮动。"
        ),
    },
    {
        "category": "finance",
        "source": "seed",
        "text": (
            "科技股估值参考：高成长AI应用公司常用PS估值，算力硬件公司参考PE与毛利率，"
            "需关注capex周期与库存拐点。"
        ),
    },
]


def seed_default_knowledge() -> list[str]:
    """Idempotent seed — skips documents already ingested this session."""
    to_ingest = []
    for doc in SEED_DOCUMENTS:
        fp = memory_fingerprint(doc["text"])
        if fp in _SEED_FINGERPRINTS:
            continue
        _SEED_FINGERPRINTS.add(fp)
        to_ingest.append(doc)

    if not to_ingest:
        logger.info("Seed knowledge already present, skipping")
        return []

    ids = ingest_batch(to_ingest)
    logger.info("Seeded %d new knowledge documents", len(ids))
    return ids
