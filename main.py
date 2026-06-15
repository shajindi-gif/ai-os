"""AI Company OS v3.1 — interactive CEO entry point."""

from __future__ import annotations

import logging
import sys

from agents import run_ceo
from config import validate_runtime
from rag import save_memory, search_knowledge, search_memory
from utils.logging_config import setup_logging
from workflows.daily import run_daily

setup_logging()
logger = logging.getLogger(__name__)


def print_banner() -> None:
    print(
        """
╔══════════════════════════════════════════╗
║       AI Company OS v3.1               ║
║  Optimized · Parallel · Autonomous       ║
╚══════════════════════════════════════════╝

Commands:
  <any text>     → run CEO workflow
  /daily         → run full daily pipeline (parallel)
  /memory <q>    → search knowledge base
  /policy <q>    → search policy knowledge
  /finance <q>   → search finance knowledge
  /save <text>   → save to knowledge base
  exit           → quit
"""
    )


def handle_command(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.lower() in {"exit", "quit", "/exit"}:
        return False

    if stripped == "/daily":
        print("\nRunning parallel daily pipeline...")
        try:
            result = run_daily()
            print(f"\nReports: {result['markdown_report']}")
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)
        return True

    if stripped.startswith("/memory "):
        _print_hits(search_memory(stripped[len("/memory ") :].strip()))
        return True

    if stripped.startswith("/policy "):
        _print_hits(search_knowledge(stripped[len("/policy ") :].strip(), category="policy"))
        return True

    if stripped.startswith("/finance "):
        _print_hits(search_knowledge(stripped[len("/finance ") :].strip(), category="finance"))
        return True

    if stripped.startswith("/save "):
        mem_id = save_memory(stripped[len("/save ") :].strip())
        print(f"\nSaved memory: {mem_id[:8]}...")
        return True

    print("\nCEO working (parallel prefetch → plan → research → deliver)...")
    try:
        result = run_ceo(stripped)
        print("\n=== RESULT ===\n")
        print(result)
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        print("Tip: set OPENAI_API_KEY in .env")

    return True


def _print_hits(hits: list) -> None:
    if not hits:
        print("\n(no memories found)")
        return
    print("\n=== MEMORIES ===")
    for idx, hit in enumerate(hits, 1):
        score = hit.get("score")
        score_str = f" [{score:.3f}]" if score is not None else ""
        print(f"{idx}.{score_str} {hit['text'][:500]}")


if __name__ == "__main__":
    for warning in validate_runtime():
        logger.warning(warning)
    print_banner()
    while True:
        try:
            task = input("\nEnter task: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not handle_command(task):
            break
