"""Agent tools: filesystem, HTTP, web search, and finance data."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config import settings
from tools.finance import analyze_market_task, get_stock, get_tech_basket
from tools.web import search_news, search_web
from utils.http_client import get_http_client

logger = logging.getLogger(__name__)

WORKSPACE = settings.workspace_dir.resolve()


def _safe_path(path: str) -> Path:
    target = (WORKSPACE / path).resolve()
    if not str(target).startswith(str(WORKSPACE)):
        raise ValueError(f"Path escapes workspace: {path}")
    return target


def read_file(path: str) -> str:
    target = _safe_path(path)
    if not target.exists():
        return f"Error: file not found: {path}"
    if not target.is_file():
        return f"Error: not a file: {path}"
    return target.read_text(encoding="utf-8", errors="replace")


def write_file(path: str, content: str) -> str:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} bytes to {path}"


def list_directory(path: str = ".") -> str:
    target = _safe_path(path)
    if not target.exists():
        return f"Error: directory not found: {path}"
    if not target.is_dir():
        return f"Error: not a directory: {path}"
    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = []
    for entry in entries:
        kind = "dir" if entry.is_dir() else "file"
        lines.append(f"[{kind}] {entry.name}")
    return "\n".join(lines) if lines else "(empty directory)"


def http_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    body: str | None = None,
    timeout: float = 15.0,
) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return "Error: only http/https URLs are supported"

    try:
        response = get_http_client().request(
            method=method.upper(),
            url=url,
            headers=headers,
            content=body.encode("utf-8") if body else None,
        )
        text = response.text[:8000]
        return json.dumps(
            {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "body": text,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return f"HTTP error: {exc}"


def fetch_webpage(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return "Error: only http/https URLs are supported"

    try:
        response = get_http_client().get(url)
        response.raise_for_status()
        content = response.text
        content = re.sub(r"<script[^>]*>.*?</script>", "", content, flags=re.DOTALL | re.IGNORECASE)
        content = re.sub(r"<style[^>]*>.*?</style>", "", content, flags=re.DOTALL | re.IGNORECASE)
        content = re.sub(r"<[^>]+>", " ", content)
        content = re.sub(r"\s+", " ", content).strip()
        return content[:6000] or "(empty page)"
    except Exception as exc:
        return f"Fetch error: {exc}"


TOOL_REGISTRY: dict[str, Any] = {
    "read_file": read_file,
    "write_file": write_file,
    "list_directory": list_directory,
    "http_request": http_request,
    "fetch_webpage": fetch_webpage,
    "search_web": search_web,
    "search_news": search_news,
    "get_stock": get_stock,
    "get_tech_basket": get_tech_basket,
    "analyze_market": analyze_market_task,
}

OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a file in the workspace sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files in a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path, default '.'"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Call an external HTTP API endpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                    "url": {"type": "string"},
                    "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                    "body": {"type": "string"},
                },
                "required": ["method", "url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "Fetch and extract text from a public webpage.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information using DuckDuckGo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search for recent news about a topic.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Get stock price history for a symbol (e.g. AAPL, 600519.SS).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "period": {"type": "string", "description": "e.g. 5d, 1mo"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_tech_basket",
            "description": "Get global tech stock basket snapshot for sector analysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "period": {"type": "string", "description": "e.g. 5d, 1mo"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_market",
            "description": "Analyze market data based on a natural language finance task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "period": {"type": "string"},
                },
                "required": ["task"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'"
    try:
        result = fn(**arguments)
        return str(result)
    except Exception as exc:
        logger.exception("Tool %s failed", name)
        return f"Tool error ({name}): {exc}"
