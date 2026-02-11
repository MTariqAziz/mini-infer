"""
Agent Runtime — FastAPI wrapper for ReAct and Multi-Agent workflows.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from react_agent import ReActAgent, create_tool_registry, AgentResult
from multi_agent import Orchestrator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "smollm2:360m")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------

prom_registry = CollectorRegistry()
AGENT_RUNS = Counter("agent_runs_total", "Total agent executions", ["agent_type"], registry=prom_registry)
AGENT_LATENCY = Histogram("agent_latency_seconds", "Agent execution latency", ["agent_type"], registry=prom_registry)
TOOL_CALLS = Counter("agent_tool_calls_total", "Total tool calls", ["tool_name"], registry=prom_registry)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ReactRequest(BaseModel):
    query: str
    model: str = ""

class ReactResponse(BaseModel):
    answer: str
    thought_trace: list[str]
    iterations: int

class MultiAgentRequest(BaseModel):
    task: str
    model: str = ""
    dynamic_spawning: bool = False

class MultiAgentResponse(BaseModel):
    output: str
    trace: list[dict]
    memory_keys: list[str]
    tasks_completed: int
    tasks_total: int

class ToolInfo(BaseModel):
    name: str
    description: str
    parameters: list[dict]

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Agent Runtime", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(prom_registry), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/tools", response_model=list[ToolInfo])
async def list_tools():
    tools = create_tool_registry()
    return [
        ToolInfo(
            name=t.name,
            description=t.description,
            parameters=[{"name": p.name, "description": p.description, "required": p.required} for p in t.parameters],
        )
        for t in tools.values()
    ]


@app.post("/react", response_model=ReactResponse)
async def run_react(req: ReactRequest):
    import time
    model = req.model or OLLAMA_MODEL
    agent = ReActAgent(model=model)

    AGENT_RUNS.labels(agent_type="react").inc()
    start = time.time()

    try:
        result: AgentResult = await agent.run(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    AGENT_LATENCY.labels(agent_type="react").observe(time.time() - start)

    return ReactResponse(
        answer=result.answer,
        thought_trace=result.thought_trace,
        iterations=result.iterations,
    )


@app.post("/multi-agent", response_model=MultiAgentResponse)
async def run_multi_agent(req: MultiAgentRequest):
    import time
    model = req.model or OLLAMA_MODEL
    orchestrator = Orchestrator(model=model, dynamic_spawning=req.dynamic_spawning)

    AGENT_RUNS.labels(agent_type="multi-agent").inc()
    start = time.time()

    try:
        result = await orchestrator.run(req.task)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Orchestrator error: {e}")

    AGENT_LATENCY.labels(agent_type="multi-agent").observe(time.time() - start)

    return MultiAgentResponse(**result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8004, reload=True)
