"""FastAPI service layer for AI Company OS v3.1."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from agents import run_ceo
from config import settings, validate_runtime
from rag import ingest_text, save_memory, search_knowledge, search_memory
from rag.store import check_qdrant_health
from workflows.daily import run_daily

logger = logging.getLogger(__name__)

_jobs: dict[str, dict[str, Any]] = {}
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from utils.logging_config import setup_logging

    setup_logging()
    warnings = validate_runtime()
    for w in warnings:
        logger.warning(w)
    yield


app = FastAPI(
    title="AI Company OS",
    description="CEO + Agents + RAG + Autonomous Workflows + Monetizable Reports",
    version="3.1.0",
    lifespan=lifespan,
)


def _check_api_key(key: str | None = Security(_api_key_header)) -> None:
    if settings.api_key and key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")


class TaskRequest(BaseModel):
    task: str = Field(..., min_length=1)


class TaskResponse(BaseModel):
    result: str


class JobResponse(BaseModel):
    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    result: str | None = None
    error: str | None = None
    created_at: str


class MemorySaveRequest(BaseModel):
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] | None = None
    category: str = "general"


class MemorySaveResponse(BaseModel):
    id: str


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    category: str | None = None


class MemoryHit(BaseModel):
    id: str
    score: float | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemorySearchResponse(BaseModel):
    results: list[MemoryHit]


class DailyRunResponse(BaseModel):
    date: str
    tasks_run: int
    markdown_report: str
    txt_report: str


class ReportListResponse(BaseModel):
    reports: list[str]


def _create_job(job_type: str) -> str:
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id": job_id,
        "type": job_type,
        "status": "pending",
        "result": None,
        "error": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return job_id


def _run_ceo_job(job_id: str, task: str) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        _jobs[job_id]["result"] = run_ceo(task)
        _jobs[job_id]["status"] = "completed"
    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)
        logger.exception("Job %s failed", job_id)


def _run_daily_job(job_id: str) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        result = run_daily()
        _jobs[job_id]["result"] = str(result)
        _jobs[job_id]["status"] = "completed"
    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)
        logger.exception("Daily job %s failed", job_id)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "3.1.0"}


@app.get("/health/ready")
def health_ready() -> dict[str, Any]:
    qdrant = check_qdrant_health()
    checks = {
        "openai_key": "ok" if settings.openai_api_key else "missing",
        "qdrant": qdrant["status"],
        "outputs_dir": "ok" if settings.outputs_dir.exists() else "missing",
        "workspace_dir": "ok" if settings.workspace_dir.exists() else "missing",
    }
    critical_ok = checks["openai_key"] == "ok"
    status = "ready" if critical_ok else "degraded"
    return {"status": status, "checks": checks, "qdrant_detail": qdrant}


@app.post("/run", response_model=TaskResponse, dependencies=[Depends(_check_api_key)])
def run(task: TaskRequest) -> TaskResponse:
    try:
        return TaskResponse(result=run_ceo(task.task))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Task execution failed") from exc


@app.post("/run/async", response_model=JobResponse, dependencies=[Depends(_check_api_key)])
def run_async(task: TaskRequest, background_tasks: BackgroundTasks) -> JobResponse:
    job_id = _create_job("ceo")
    background_tasks.add_task(_run_ceo_job, job_id, task.task)
    return JobResponse(job_id=job_id, status="pending")


@app.post("/daily", response_model=DailyRunResponse, dependencies=[Depends(_check_api_key)])
def daily_run() -> DailyRunResponse:
    try:
        result = run_daily()
        return DailyRunResponse(
            date=result["date"],
            tasks_run=result["tasks_run"],
            markdown_report=result["markdown_report"],
            txt_report=result["txt_report"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Daily pipeline failed") from exc


@app.post("/daily/async", response_model=JobResponse, dependencies=[Depends(_check_api_key)])
def daily_async(background_tasks: BackgroundTasks) -> JobResponse:
    job_id = _create_job("daily")
    background_tasks.add_task(_run_daily_job, job_id)
    return JobResponse(job_id=job_id, status="pending")


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> JobStatusResponse:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**job)


@app.get("/reports", response_model=ReportListResponse)
def list_reports() -> ReportListResponse:
    out_dir = settings.outputs_dir
    if not out_dir.exists():
        return ReportListResponse(reports=[])
    reports = sorted(
        [p.name for p in out_dir.iterdir() if p.suffix in {".md", ".txt"}],
        reverse=True,
    )
    return ReportListResponse(reports=reports)


@app.get("/reports/{filename}")
def get_report(filename: str) -> dict[str, str]:
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    filepath = settings.outputs_dir / filename
    if not filepath.exists() or not filepath.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return {"filename": filename, "content": filepath.read_text(encoding="utf-8")}


@app.post("/memory/save", response_model=MemorySaveResponse, dependencies=[Depends(_check_api_key)])
def memory_save(req: MemorySaveRequest) -> MemorySaveResponse:
    try:
        if req.category and req.category != "general":
            memory_id = ingest_text(req.text, category=req.category)
        else:
            memory_id = save_memory(req.text, metadata=req.metadata)
        return MemorySaveResponse(id=memory_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Memory save failed") from exc


@app.post("/memory/search", response_model=MemorySearchResponse)
def memory_search(req: MemorySearchRequest) -> MemorySearchResponse:
    try:
        hits = (
            search_knowledge(req.query, top_k=req.top_k, category=req.category)
            if req.category
            else search_memory(req.query, top_k=req.top_k)
        )
        return MemorySearchResponse(
            results=[
                MemoryHit(
                    id=h["id"],
                    score=h.get("score"),
                    text=h["text"],
                    metadata=h.get("metadata", {}),
                )
                for h in hits
            ]
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Memory search failed") from exc
