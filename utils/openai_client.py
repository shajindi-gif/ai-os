"""Shared OpenAI client singleton."""

from __future__ import annotations

from openai import OpenAI

from config import settings

_client: OpenAI | None = None


def get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key or None)
    return _client
