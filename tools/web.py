"""Web search tools with shared HTTP client."""

from __future__ import annotations

import json
import logging
from urllib.parse import quote_plus

from utils.http_client import get_http_client
from utils.retry import retry_call

logger = logging.getLogger(__name__)


def search_web(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo Instant Answer API."""
    url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_redirect=1"

    def _fetch():
        response = get_http_client().get(url)
        response.raise_for_status()
        return response.json()

    try:
        data = retry_call(_fetch, max_attempts=2, label="web_search")
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        return json.dumps({"error": str(exc), "query": query}, ensure_ascii=False)

    results = []
    if data.get("AbstractText"):
        results.append(
            {
                "title": data.get("Heading") or "Summary",
                "snippet": data["AbstractText"],
                "url": data.get("AbstractURL", ""),
            }
        )

    for topic in data.get("RelatedTopics", [])[:max_results]:
        if isinstance(topic, dict) and topic.get("Text"):
            results.append(
                {
                    "title": topic.get("Text", "")[:80],
                    "snippet": topic.get("Text", ""),
                    "url": topic.get("FirstURL", ""),
                }
            )

    return json.dumps(
        {"query": query, "results": results[:max_results]},
        ensure_ascii=False,
    )


def search_news(query: str) -> str:
    return search_web(f"{query} 最新 新闻", max_results=8)
