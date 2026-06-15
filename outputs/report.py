"""Monetizable report output layer."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from config import settings

logger = logging.getLogger(__name__)

REPORT_TYPES = {
    "daily": "AI Company Daily Report",
    "policy": "Policy Analysis Report",
    "investment": "Investment Research Report",
    "general": "AI Company Report",
}


def _outputs_dir() -> Path:
    path = settings.outputs_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def generate_report(
    text: str,
    filename: str,
    *,
    report_type: str = "general",
    metadata: dict[str, Any] | None = None,
) -> Path:
    out_dir = _outputs_dir()
    title = REPORT_TYPES.get(report_type, REPORT_TYPES["general"])
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    meta_lines = [f"- **Generated**: {now}", f"- **Type**: {report_type}"]
    if metadata:
        for key, value in metadata.items():
            meta_lines.append(f"- **{key}**: {value}")

    content = (
        f"# {title}\n\n"
        f"{'\n'.join(meta_lines)}\n\n"
        "---\n\n"
        f"{text}\n"
    )

    filepath = out_dir / f"{filename}.md"
    filepath.write_text(content, encoding="utf-8")
    logger.info("Report saved: %s", filepath)
    return filepath


def generate_daily_bundle(
    results: list[dict[str, str]],
    date_str: str | None = None,
) -> Path:
    date_str = date_str or datetime.now().strftime("%Y-%m-%d")
    sections = [f"## {item['task']}\n\n{item['result']}" for item in results]
    body = "\n\n---\n\n".join(sections)
    return generate_report(
        body,
        filename=date_str,
        report_type="daily",
        metadata={"tasks": len(results)},
    )


def generate_txt_summary(results: list[str], date_str: str | None = None) -> Path:
    date_str = date_str or str(datetime.now().date())
    out_dir = _outputs_dir()
    filepath = out_dir / f"{date_str}.txt"
    filepath.write_text("\n\n".join(results), encoding="utf-8")
    logger.info("TXT summary saved: %s", filepath)
    return filepath
