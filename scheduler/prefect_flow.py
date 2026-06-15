"""Prefect scheduler for autonomous AI company operations."""

from __future__ import annotations

import logging

from prefect import flow, task
from prefect.schedules import Cron

from config import settings
from workflows.daily import run_daily

logger = logging.getLogger(__name__)


@task(name="run-daily-pipeline", retries=2, retry_delay_seconds=60)
def run_pipeline() -> dict:
    return run_daily()


@flow(name="ai-company-v3-flow", log_prints=True)
def ai_company_flow() -> dict:
    """Autonomous daily AI company pipeline."""
    result = run_pipeline()
    logger.info("Pipeline complete: %s", result["markdown_report"])
    return result


def deploy_scheduled_flow() -> None:
    """Deploy v3 flow with cron schedule for无人运行."""
    ai_company_flow.serve(
        name="ai-company-v3",
        schedules=[Cron(settings.prefect_schedule_cron, timezone="Asia/Shanghai")],
        tags=["ai-company", "v3", "daily", "autonomous"],
    )


if __name__ == "__main__":
    import sys

    from utils.logging_config import setup_logging

    setup_logging()

    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        logger.info("Starting v3 autonomous scheduler...")
        deploy_scheduled_flow()
    else:
        logger.info("Running one-shot v3 pipeline...")
        ai_company_flow()
