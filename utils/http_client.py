"""Shared HTTP client with connection reuse."""

from __future__ import annotations

import httpx

_client: httpx.Client | None = None


def get_http_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "AI-Company-OS/3.1"},
        )
    return _client
