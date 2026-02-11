"""
Model Registry & Versioning API (Platform Service)
Adapted from Project 05.01. Changes: port 8001, env-configurable paths, /metrics endpoint.
"""

import hashlib
import json
import os
import re
import shutil
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_PATH = Path(os.environ.get("DB_PATH", Path(__file__).resolve().parent / "registry.db"))
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parent / "artifacts"))
STAGE_ORDER = ["dev", "staging", "production"]

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------

prom_registry = CollectorRegistry()
REGISTRY_MODELS = Gauge("registry_models_total", "Total registered models", registry=prom_registry)
REGISTRY_VERSIONS = Gauge("registry_versions_total", "Total model versions", registry=prom_registry)
REGISTRY_REQUESTS = Counter("registry_requests_total", "Total registry API requests", ["endpoint"], registry=prom_registry)

# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class ModelCreate(BaseModel):
    name: str
    description: str = ""

class ModelResponse(BaseModel):
    name: str
    description: str
    created_at: str
    version_count: int = 0

class VersionResponse(BaseModel):
    id: int
    model_name: str
    version: str
    stage: str
    artifact_path: str | None
    file_hash: str | None
    file_size: int | None
    dataset_hash: str | None
    training_config: dict | None
    parent_model: str | None
    metrics: dict | None
    created_at: str

class StageUpdate(BaseModel):
    stage: str
    force: bool = False

class WebhookCreate(BaseModel):
    url: str
    events: str

class WebhookResponse(BaseModel):
    id: int
    model_name: str
    url: str
    events: str
    created_at: str

class ComparisonResponse(BaseModel):
    model_name: str
    version_1: str
    version_2: str
    metrics_diff: dict | None
    config_diff: dict | None
    lineage_comparison: dict

class LineageNode(BaseModel):
    model_name: str
    version: str
    parent_model: str | None
    dataset_hash: str | None
    created_at: str

class HealthResponse(BaseModel):
    status: str
    timestamp: str

class StatsResponse(BaseModel):
    total_models: int
    total_versions: int
    total_artifacts_size_bytes: int
    versions_by_stage: dict[str, int]

# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db() -> None:
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS models (
            name TEXT PRIMARY KEY,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT REFERENCES models(name),
            version TEXT,
            stage TEXT DEFAULT 'dev',
            artifact_path TEXT,
            file_hash TEXT,
            file_size INTEGER,
            dataset_hash TEXT,
            training_config TEXT,
            parent_model TEXT,
            metrics TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(model_name, version)
        );
        CREATE TABLE IF NOT EXISTS webhooks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT REFERENCES models(name),
            url TEXT,
            events TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    conn.close()

def _update_gauges():
    conn = get_db()
    try:
        m = conn.execute("SELECT COUNT(*) as c FROM models").fetchone()["c"]
        v = conn.execute("SELECT COUNT(*) as c FROM versions").fetchone()["c"]
        REGISTRY_MODELS.set(m)
        REGISTRY_VERSIONS.set(v)
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def next_version(current: str) -> str:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)$", current)
    if not m:
        raise ValueError(f"Invalid semantic version: {current}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return f"{major}.{minor + 1}.{patch}"

def get_latest_version(conn: sqlite3.Connection, model_name: str) -> str | None:
    row = conn.execute(
        "SELECT version FROM versions WHERE model_name = ? ORDER BY id DESC LIMIT 1",
        (model_name,),
    ).fetchone()
    return row["version"] if row else None

def row_to_version_response(row: sqlite3.Row) -> VersionResponse:
    training_config = None
    if row["training_config"]:
        try:
            training_config = json.loads(row["training_config"])
        except (json.JSONDecodeError, TypeError):
            pass
    metrics = None
    if row["metrics"]:
        try:
            metrics = json.loads(row["metrics"])
        except (json.JSONDecodeError, TypeError):
            pass
    return VersionResponse(
        id=row["id"], model_name=row["model_name"], version=row["version"],
        stage=row["stage"], artifact_path=row["artifact_path"],
        file_hash=row["file_hash"], file_size=row["file_size"],
        dataset_hash=row["dataset_hash"], training_config=training_config,
        parent_model=row["parent_model"], metrics=metrics,
        created_at=row["created_at"],
    )

async def fire_webhooks(model_name: str, event: str, payload: dict) -> None:
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM webhooks WHERE model_name = ?", (model_name,)).fetchall()
        for row in rows:
            events = [e.strip() for e in row["events"].split(",")]
            if event in events:
                try:
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        await client.post(row["url"], json={"event": event, "model_name": model_name, "payload": payload})
                except Exception:
                    pass
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _update_gauges()
    yield

app = FastAPI(title="Model Registry", version="0.1.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Health, Stats, Metrics
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", timestamp=datetime.now(timezone.utc).isoformat())

@app.get("/metrics")
async def metrics_endpoint():
    _update_gauges()
    return PlainTextResponse(generate_latest(prom_registry), media_type="text/plain; version=0.0.4; charset=utf-8")

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    REGISTRY_REQUESTS.labels(endpoint="stats").inc()
    conn = get_db()
    try:
        total_models = conn.execute("SELECT COUNT(*) as c FROM models").fetchone()["c"]
        total_versions = conn.execute("SELECT COUNT(*) as c FROM versions").fetchone()["c"]
        total_size = conn.execute("SELECT COALESCE(SUM(file_size), 0) as s FROM versions").fetchone()["s"]
        stage_rows = conn.execute("SELECT stage, COUNT(*) as c FROM versions GROUP BY stage").fetchall()
        return StatsResponse(
            total_models=total_models, total_versions=total_versions,
            total_artifacts_size_bytes=total_size,
            versions_by_stage={row["stage"]: row["c"] for row in stage_rows},
        )
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Models CRUD
# ---------------------------------------------------------------------------

@app.post("/models", response_model=ModelResponse, status_code=201)
async def create_model(model: ModelCreate):
    REGISTRY_REQUESTS.labels(endpoint="create_model").inc()
    conn = get_db()
    try:
        if conn.execute("SELECT * FROM models WHERE name = ?", (model.name,)).fetchone():
            raise HTTPException(status_code=409, detail=f"Model '{model.name}' already exists")
        conn.execute("INSERT INTO models (name, description) VALUES (?, ?)", (model.name, model.description))
        conn.commit()
        row = conn.execute("SELECT * FROM models WHERE name = ?", (model.name,)).fetchone()
        await fire_webhooks(model.name, "registration", {"name": model.name})
        _update_gauges()
        return ModelResponse(name=row["name"], description=row["description"], created_at=row["created_at"], version_count=0)
    finally:
        conn.close()

@app.get("/models", response_model=list[ModelResponse])
async def list_models(search: str | None = None):
    REGISTRY_REQUESTS.labels(endpoint="list_models").inc()
    conn = get_db()
    try:
        if search:
            rows = conn.execute("SELECT * FROM models WHERE name LIKE ? OR description LIKE ?", (f"%{search}%", f"%{search}%")).fetchall()
        else:
            rows = conn.execute("SELECT * FROM models").fetchall()
        results = []
        for row in rows:
            count = conn.execute("SELECT COUNT(*) as c FROM versions WHERE model_name = ?", (row["name"],)).fetchone()["c"]
            results.append(ModelResponse(name=row["name"], description=row["description"], created_at=row["created_at"], version_count=count))
        return results
    finally:
        conn.close()

@app.get("/models/{name}", response_model=ModelResponse)
async def get_model(name: str):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        count = conn.execute("SELECT COUNT(*) as c FROM versions WHERE model_name = ?", (name,)).fetchone()["c"]
        return ModelResponse(name=row["name"], description=row["description"], created_at=row["created_at"], version_count=count)
    finally:
        conn.close()

@app.delete("/models/{name}", status_code=204)
async def delete_model(name: str):
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone():
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        conn.execute("DELETE FROM webhooks WHERE model_name = ?", (name,))
        conn.execute("DELETE FROM versions WHERE model_name = ?", (name,))
        conn.execute("DELETE FROM models WHERE name = ?", (name,))
        conn.commit()
        artifact_dir = ARTIFACTS_DIR / name
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir)
        _update_gauges()
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------

@app.post("/models/{name}/versions", response_model=VersionResponse, status_code=201)
async def create_version(
    name: str, file: Annotated[UploadFile, File()],
    version: Annotated[str | None, Form()] = None,
    dataset_hash: Annotated[str | None, Form()] = None,
    training_config: Annotated[str | None, Form()] = None,
    parent_model: Annotated[str | None, Form()] = None,
    metrics: Annotated[str | None, Form()] = None,
):
    REGISTRY_REQUESTS.labels(endpoint="create_version").inc()
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone():
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        if not version:
            latest = get_latest_version(conn, name)
            version = next_version(latest) if latest else "1.0.0"
        if not re.match(r"^\d+\.\d+\.\d+$", version):
            raise HTTPException(status_code=400, detail=f"Invalid semantic version: {version}")
        if conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone():
            raise HTTPException(status_code=409, detail=f"Version '{version}' already exists")

        content = await file.read()
        file_hash = compute_sha256(content)
        file_size = len(content)
        version_dir = ARTIFACTS_DIR / name / version
        version_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = version_dir / (file.filename or "artifact.bin")
        artifact_path.write_bytes(content)

        if training_config:
            try:
                json.loads(training_config)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="training_config must be valid JSON")
        if metrics:
            try:
                json.loads(metrics)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="metrics must be valid JSON")

        conn.execute(
            """INSERT INTO versions (model_name, version, artifact_path, file_hash, file_size,
               dataset_hash, training_config, parent_model, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (name, version, str(artifact_path), file_hash, file_size, dataset_hash, training_config, parent_model, metrics),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone()
        _update_gauges()
        return row_to_version_response(row)
    finally:
        conn.close()

@app.get("/models/{name}/versions", response_model=list[VersionResponse])
async def list_versions(name: str, stage: str | None = None):
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone():
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        if stage:
            rows = conn.execute("SELECT * FROM versions WHERE model_name = ? AND stage = ? ORDER BY id", (name, stage)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM versions WHERE model_name = ? ORDER BY id", (name,)).fetchall()
        return [row_to_version_response(row) for row in rows]
    finally:
        conn.close()

@app.get("/models/{name}/versions/{version}", response_model=VersionResponse)
async def get_version(name: str, version: str):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Version '{version}' not found for model '{name}'")
        return row_to_version_response(row)
    finally:
        conn.close()

@app.get("/models/{name}/versions/{version}/download")
async def download_artifact(name: str, version: str):
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Version '{version}' not found")
        artifact_path = Path(row["artifact_path"])
        if not artifact_path.exists():
            raise HTTPException(status_code=404, detail="Artifact file not found on disk")
        return FileResponse(path=str(artifact_path), filename=artifact_path.name, media_type="application/octet-stream")
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Stage Promotion
# ---------------------------------------------------------------------------

@app.put("/models/{name}/versions/{version}/stage", response_model=VersionResponse)
async def update_stage(name: str, version: str, update: StageUpdate):
    REGISTRY_REQUESTS.labels(endpoint="promote").inc()
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Version '{version}' not found")
        new_stage = update.stage.lower()
        if new_stage not in STAGE_ORDER:
            raise HTTPException(status_code=400, detail=f"Invalid stage '{new_stage}'")
        current_stage = row["stage"]
        current_idx = STAGE_ORDER.index(current_stage)
        new_idx = STAGE_ORDER.index(new_stage)
        if not update.force:
            if new_idx <= current_idx:
                raise HTTPException(status_code=400, detail=f"Cannot move from '{current_stage}' to '{new_stage}'. Use force=true.")
            if new_idx - current_idx > 1:
                raise HTTPException(status_code=400, detail=f"Cannot skip stages. Use force=true.")
        conn.execute("UPDATE versions SET stage = ? WHERE model_name = ? AND version = ?", (new_stage, name, version))
        conn.commit()
        updated_row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, version)).fetchone()
        await fire_webhooks(name, "promotion", {"version": version, "from_stage": current_stage, "to_stage": new_stage})
        return row_to_version_response(updated_row)
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Comparison & Lineage
# ---------------------------------------------------------------------------

@app.get("/models/{name}/compare", response_model=ComparisonResponse)
async def compare_versions(name: str, v1: Annotated[str, Query()], v2: Annotated[str, Query()]):
    conn = get_db()
    try:
        row1 = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, v1)).fetchone()
        if not row1:
            raise HTTPException(status_code=404, detail=f"Version '{v1}' not found")
        row2 = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (name, v2)).fetchone()
        if not row2:
            raise HTTPException(status_code=404, detail=f"Version '{v2}' not found")

        metrics1 = json.loads(row1["metrics"]) if row1["metrics"] else {}
        metrics2 = json.loads(row2["metrics"]) if row2["metrics"] else {}
        metrics_diff = None
        if metrics1 or metrics2:
            all_keys = set(list(metrics1.keys()) + list(metrics2.keys()))
            metrics_diff = {}
            for key in all_keys:
                val1, val2 = metrics1.get(key), metrics2.get(key)
                entry: dict = {v1: val1, v2: val2}
                if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                    entry["delta"] = round(val2 - val1, 6)
                metrics_diff[key] = entry

        config1 = json.loads(row1["training_config"]) if row1["training_config"] else {}
        config2 = json.loads(row2["training_config"]) if row2["training_config"] else {}
        config_diff = None
        if config1 or config2:
            all_keys = set(list(config1.keys()) + list(config2.keys()))
            config_diff = {key: {v1: config1.get(key), v2: config2.get(key)} for key in all_keys if config1.get(key) != config2.get(key)}

        lineage_comparison = {
            v1: {"parent_model": row1["parent_model"], "dataset_hash": row1["dataset_hash"], "stage": row1["stage"], "file_hash": row1["file_hash"], "file_size": row1["file_size"]},
            v2: {"parent_model": row2["parent_model"], "dataset_hash": row2["dataset_hash"], "stage": row2["stage"], "file_hash": row2["file_hash"], "file_size": row2["file_size"]},
        }
        return ComparisonResponse(model_name=name, version_1=v1, version_2=v2, metrics_diff=metrics_diff, config_diff=config_diff, lineage_comparison=lineage_comparison)
    finally:
        conn.close()

@app.get("/models/{name}/lineage/{version}", response_model=list[LineageNode])
async def get_lineage(name: str, version: str):
    conn = get_db()
    try:
        chain: list[LineageNode] = []
        current_model, current_version = name, version
        visited: set[tuple[str, str]] = set()
        while current_model and current_version:
            if (current_model, current_version) in visited:
                break
            visited.add((current_model, current_version))
            row = conn.execute("SELECT * FROM versions WHERE model_name = ? AND version = ?", (current_model, current_version)).fetchone()
            if not row:
                break
            chain.append(LineageNode(model_name=row["model_name"], version=row["version"], parent_model=row["parent_model"], dataset_hash=row["dataset_hash"], created_at=row["created_at"]))
            parent = row["parent_model"]
            if not parent:
                break
            if ":" in parent:
                parts = parent.split(":", 1)
                current_model, current_version = parts[0], parts[1]
            else:
                latest = get_latest_version(conn, parent)
                if not latest:
                    break
                current_model, current_version = parent, latest
        return chain
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Webhooks
# ---------------------------------------------------------------------------

@app.post("/models/{name}/webhooks", response_model=WebhookResponse, status_code=201)
async def create_webhook(name: str, webhook: WebhookCreate):
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone():
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        cursor = conn.execute("INSERT INTO webhooks (model_name, url, events) VALUES (?, ?, ?)", (name, webhook.url, webhook.events))
        conn.commit()
        row = conn.execute("SELECT * FROM webhooks WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return WebhookResponse(id=row["id"], model_name=row["model_name"], url=row["url"], events=row["events"], created_at=row["created_at"])
    finally:
        conn.close()

@app.get("/models/{name}/webhooks", response_model=list[WebhookResponse])
async def list_webhooks(name: str):
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone():
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        rows = conn.execute("SELECT * FROM webhooks WHERE model_name = ?", (name,)).fetchall()
        return [WebhookResponse(id=r["id"], model_name=r["model_name"], url=r["url"], events=r["events"], created_at=r["created_at"]) for r in rows]
    finally:
        conn.close()

@app.delete("/models/{name}/webhooks/{webhook_id}", status_code=204)
async def delete_webhook(name: str, webhook_id: int):
    conn = get_db()
    try:
        if not conn.execute("SELECT * FROM webhooks WHERE id = ? AND model_name = ?", (webhook_id, name)).fetchone():
            raise HTTPException(status_code=404, detail="Webhook not found")
        conn.execute("DELETE FROM webhooks WHERE id = ?", (webhook_id,))
        conn.commit()
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
