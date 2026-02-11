"""
Fine-Tuning Service — FastAPI wrapper around pipeline.py
Provides job submission, tracking, and status endpoints.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field

from pipeline import TrainingConfig, TrainingResult, run_training

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/data/outputs")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "file:///data/mlruns")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------

prom_registry = CollectorRegistry()
JOBS_SUBMITTED = Counter("finetune_jobs_submitted", "Jobs submitted", registry=prom_registry)
JOBS_COMPLETED = Counter("finetune_jobs_completed", "Jobs completed", registry=prom_registry)
JOBS_FAILED = Counter("finetune_jobs_failed", "Jobs failed", registry=prom_registry)
JOBS_ACTIVE = Gauge("finetune_jobs_active", "Currently running jobs", registry=prom_registry)

# ---------------------------------------------------------------------------
# Job tracking
# ---------------------------------------------------------------------------

jobs: dict[str, dict[str, Any]] = {}


class JobSubmit(BaseModel):
    model: str = Field(default="")
    epochs: int = Field(default=3, ge=1, le=100)
    lora_rank: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=8, le=256)
    batch_size: int = Field(default=2, ge=1, le=16)
    qlora: bool = False


class JobResponse(BaseModel):
    job_id: str
    status: str
    model: str
    epochs: int
    created_at: str
    completed_at: str | None = None
    result: dict | None = None
    logs: list[str] = []


# ---------------------------------------------------------------------------
# Background training
# ---------------------------------------------------------------------------

async def _run_job(job_id: str, config: TrainingConfig):
    """Run training in a background thread."""
    JOBS_ACTIVE.inc()
    jobs[job_id]["status"] = "running"

    def log_cb(msg: str):
        jobs[job_id]["logs"].append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    try:
        result = await asyncio.to_thread(run_training, config, log_cb)
        jobs[job_id]["result"] = {
            "status": result.status,
            "eval_loss": result.eval_loss,
            "eval_perplexity": result.eval_perplexity,
            "adapter_dir": result.adapter_dir,
            "error": result.error,
            "samples": result.samples[:3],
        }
        if result.status == "completed":
            jobs[job_id]["status"] = "completed"
            JOBS_COMPLETED.inc()
        else:
            jobs[job_id]["status"] = "failed"
            JOBS_FAILED.inc()
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["result"] = {"status": "failed", "error": str(e)}
        JOBS_FAILED.inc()
    finally:
        jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
        JOBS_ACTIVE.dec()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Fine-Tuning Service", version="1.0.0")


@app.get("/health")
async def health():
    active = sum(1 for j in jobs.values() if j["status"] == "running")
    return {"status": "ok", "active_jobs": active, "total_jobs": len(jobs)}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(prom_registry), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/jobs", response_model=JobResponse, status_code=201)
async def submit_job(req: JobSubmit):
    job_id = uuid.uuid4().hex[:12]
    model = req.model or DEFAULT_MODEL

    config = TrainingConfig(
        model=model,
        data="sample_data.jsonl",
        output=OUTPUT_DIR,
        epochs=req.epochs,
        lora_rank=req.lora_rank,
        lora_alpha=req.lora_alpha,
        batch_size=req.batch_size,
        qlora=req.qlora,
        mlflow_tracking_uri=MLFLOW_URI,
    )

    now = datetime.now(timezone.utc).isoformat()
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "model": model,
        "epochs": req.epochs,
        "created_at": now,
        "completed_at": None,
        "result": None,
        "logs": [],
    }

    JOBS_SUBMITTED.inc()
    asyncio.create_task(_run_job(job_id, config))

    return JobResponse(**jobs[job_id])


@app.get("/jobs", response_model=list[JobResponse])
async def list_jobs():
    return [JobResponse(**j) for j in jobs.values()]


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return JobResponse(**jobs[job_id])


@app.get("/jobs/{job_id}/logs")
async def get_job_logs(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return {"job_id": job_id, "logs": jobs[job_id]["logs"]}


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    if jobs[job_id]["status"] == "running":
        jobs[job_id]["status"] = "cancelled"
        return {"job_id": job_id, "status": "cancelled"}
    return {"job_id": job_id, "status": jobs[job_id]["status"], "message": "Job is not running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)
