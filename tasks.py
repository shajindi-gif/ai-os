"""Scheduled AI company workflows — v2 compat, delegates to v3 scheduler."""

from scheduler.prefect_flow import ai_company_flow, deploy_scheduled_flow

__all__ = ["ai_company_flow", "deploy_scheduled_flow"]

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        print("Starting Prefect scheduled worker (v3)...")
        deploy_scheduled_flow()
    else:
        print("Running one-shot daily flow (v3)...")
        ai_company_flow()
