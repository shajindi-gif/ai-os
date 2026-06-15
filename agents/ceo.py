"""v3 CEO: parallel prefetch + optimized agent dispatch."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents.graph import run_agent
from rag.ingest import search_knowledge
from rag.store import format_memories_for_prompt
from tools.finance import analyze_market_task
from tools.web import search_web

logger = logging.getLogger(__name__)

FINANCE_KEYWORDS = ("股票", "A股", "投资", "板块", "行情", "基金", "量化")
POLICY_KEYWORDS = ("政策", "园区", "徐汇", "张江", "创业", "补贴", "申报")
NEWS_KEYWORDS = ("新闻", "行业", "动态", "日报", "趋势")


def _match_keywords(task: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in task for kw in keywords)


def _safe_job(fn: Callable[[], tuple[str, str] | None]) -> tuple[str, str] | None:
    try:
        return fn()
    except Exception as exc:
        logger.warning("Prefetch job failed: %s", exc)
        return None


def _prefetch_context(task: str) -> str:
    """Parallel prefetch of finance, web, and knowledge data."""
    jobs: list[Callable[[], tuple[str, str] | None]] = []

    if _match_keywords(task, FINANCE_KEYWORDS):
        jobs.append(lambda: ("Market Data", analyze_market_task(task)))

    if _match_keywords(task, NEWS_KEYWORDS):
        jobs.append(lambda: ("Web Search", search_web(task)))

    if _match_keywords(task, POLICY_KEYWORDS):
        def _policy():
            hits = search_knowledge(task, category="policy", top_k=5)
            if hits:
                return ("Policy Knowledge", format_memories_for_prompt(hits))
            return None
        jobs.append(_policy)
    elif _match_keywords(task, FINANCE_KEYWORDS):
        def _finance_kb():
            hits = search_knowledge(task, category="finance", top_k=3)
            if hits:
                return ("Finance Knowledge", format_memories_for_prompt(hits))
            return None
        jobs.append(_finance_kb)
    elif not jobs:
        def _general():
            hits = search_knowledge(task, top_k=3)
            if hits:
                return ("Knowledge Base", format_memories_for_prompt(hits))
            return None
        jobs.append(_general)

    sections: list[str] = []
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        futures = [pool.submit(_safe_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            if result:
                label, content = result
                sections.append(f"## {label}\n{content}")

    return "\n\n".join(sections)


def run_ceo(task: str) -> str:
    """CEO entry: parallel prefetch → optimized agent graph."""
    logger.info("CEO analyzing task: %s", task[:80])
    prefetch = _prefetch_context(task)
    return run_agent(task, prefetch=prefetch)
