"""Daily autonomous workflow with parallel task execution."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from agents.ceo import run_ceo
from config import settings
from outputs.report import generate_daily_bundle, generate_txt_summary
from rag.ingest import ingest_text, seed_default_knowledge

logger = logging.getLogger(__name__)


def _run_single_task(task: str, today: str) -> dict[str, str]:
    logger.info("Running daily task: %s", task)
    try:
        result = run_ceo(task)
        try:
            ingest_text(
                f"Daily Report [{today}] {task}\n{result}",
                category="general",
                source="daily_workflow",
            )
        except Exception as exc:
            logger.warning("Failed to ingest result to RAG: %s", exc)
        return {"task": task, "result": result, "status": "ok"}
    except Exception as exc:
        logger.exception("Daily task failed: %s", task)
        return {"task": task, "result": f"Task failed: {exc}", "status": "error"}


def run_daily(tasks: list[str] | None = None) -> dict:
    """Run all daily tasks in parallel and produce sellable reports."""
    task_list = tasks or settings.daily_tasks
    today = datetime.now().strftime("%Y-%m-%d")
    workers = min(settings.daily_parallel_workers, len(task_list))

    logger.info("AI Company OS v3 Daily Run — %s, %d tasks, %d workers", today, len(task_list), workers)

    try:
        seed_default_knowledge()
    except Exception as exc:
        logger.warning("Knowledge seed skipped: %s", exc)

    results: list[dict[str, str]] = []
    plain_results: list[str] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_single_task, task, today): task for task in task_list}
        for future in as_completed(futures):
            item = future.result()
            results.append({"task": item["task"], "result": item["result"]})
            plain_results.append(f"### {item['task']}\n\n{item['result']}")

    results.sort(key=lambda r: task_list.index(r["task"]))

    md_path = generate_daily_bundle(results, date_str=today)
    txt_path = generate_txt_summary(plain_results, date_str=today)

    logger.info("Daily report generated: %s", md_path)
    return {
        "date": today,
        "tasks_run": len(task_list),
        "markdown_report": str(md_path),
        "txt_report": str(txt_path),
        "results": results,
    }


if __name__ == "__main__":
    from utils.logging_config import setup_logging

    setup_logging()
    run_daily()
