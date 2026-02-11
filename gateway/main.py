"""
AI Inference Platform — API Gateway
====================================
Adapted from Project 03.03 (Multi-Tenant Inference Router).
Adds reverse-proxy routing to downstream microservices:
  - Model Registry, RAG, Fine-Tuning, Agent Runtime
Keeps existing completions flow (queued workers → Ollama via Traefik).
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import redis.asyncio as redis
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TENANTS_FILE = Path(__file__).parent / "tenants.yaml"
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "smollm2:360m")
MAX_QUEUE_SIZE = int(os.environ.get("MAX_QUEUE_SIZE", "50"))
WORKER_COUNT = int(os.environ.get("WORKER_COUNT", "4"))

# Downstream service URLs
REGISTRY_BASE = os.environ.get("REGISTRY_BASE", "http://localhost:8001")
RAG_BASE = os.environ.get("RAG_BASE", "http://localhost:8002")
FINETUNE_BASE = os.environ.get("FINETUNE_BASE", "http://localhost:8003")
AGENT_BASE = os.environ.get("AGENT_BASE", "http://localhost:8004")

SERVICE_MAP: dict[str, str] = {
    "registry": REGISTRY_BASE,
    "rag": RAG_BASE,
    "finetune": FINETUNE_BASE,
    "agent": AGENT_BASE,
}


# ---------------------------------------------------------------------------
# Tenant model
# ---------------------------------------------------------------------------

@dataclass
class Tenant:
    id: str
    api_key: str
    tier: str
    rate_limit: int
    priority: int
    model: str | None
    total_requests: int = field(default=0, repr=False)
    total_tokens: int = field(default=0, repr=False)
    total_errors: int = field(default=0, repr=False)


def load_tenants(path: Path = TENANTS_FILE) -> dict[str, Tenant]:
    raw = yaml.safe_load(path.read_text())
    tenants: dict[str, Tenant] = {}
    for t in raw["tenants"]:
        tenant = Tenant(
            id=t["id"],
            api_key=t["api_key"],
            tier=t["tier"],
            rate_limit=t["rate_limit"],
            priority=t["priority"],
            model=t.get("model"),
        )
        tenants[tenant.api_key] = tenant
    return tenants


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

prom_registry = CollectorRegistry()

REQUEST_COUNT = Counter(
    "request_count", "Total requests",
    ["tenant_id", "tier", "model", "status"],
    registry=prom_registry,
)
REQUEST_LATENCY = Histogram(
    "request_latency_seconds", "Request latency",
    ["tenant_id", "tier"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
    registry=prom_registry,
)
TOKENS_GENERATED = Counter(
    "tokens_generated", "Total tokens generated",
    ["tenant_id", "model"],
    registry=prom_registry,
)
QUEUE_DEPTH = Gauge(
    "queue_depth", "Queue depth per tenant",
    ["tenant_id"],
    registry=prom_registry,
)
RATE_LIMIT_HITS = Counter(
    "rate_limit_hits", "Rate-limit rejections",
    ["tenant_id"],
    registry=prom_registry,
)
PROXY_REQUESTS = Counter(
    "proxy_requests", "Proxied requests to downstream services",
    ["service", "method", "status"],
    registry=prom_registry,
)


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

class SlidingWindowRateLimiter:
    def __init__(self, redis_client: redis.Redis, window_seconds: int = 60):
        self.redis = redis_client
        self.window = window_seconds

    async def is_allowed(self, tenant_id: str, limit: int) -> tuple[bool, int]:
        key = f"ratelimit:{tenant_id}"
        now = time.time()
        window_start = now - self.window

        pipe = self.redis.pipeline(transaction=True)
        pipe.zremrangebyscore(key, "-inf", window_start)
        pipe.zcard(key)
        pipe.execute()

        results = await pipe.execute()
        current_count = results[1]

        if current_count >= limit:
            oldest = await self.redis.zrange(key, 0, 0, withscores=True)
            if oldest:
                retry_after = int(self.window - (now - oldest[0][1])) + 1
            else:
                retry_after = 1
            return False, max(retry_after, 1)

        member = f"{now}:{id(object())}"
        pipe2 = self.redis.pipeline(transaction=True)
        pipe2.zadd(key, {member: now})
        pipe2.expire(key, self.window + 10)
        await pipe2.execute()

        return True, 0


# ---------------------------------------------------------------------------
# Weighted Fair Queue
# ---------------------------------------------------------------------------

@dataclass(order=True)
class QueueItem:
    sort_key: float = field(compare=True)
    tenant_id: str = field(compare=False)
    request_body: dict = field(compare=False)
    model: str = field(compare=False)
    future: asyncio.Future = field(compare=False)
    enqueue_time: float = field(compare=False)


class WeightedFairQueue:
    def __init__(self, maxsize: int = MAX_QUEUE_SIZE):
        self._queue: asyncio.PriorityQueue[QueueItem] = asyncio.PriorityQueue(maxsize=0)
        self._tenant_counts: dict[str, int] = {}
        self._maxsize = maxsize
        self._lock = asyncio.Lock()
        self._all_items: list[QueueItem] = []

    @property
    def tenant_counts(self) -> dict[str, int]:
        return dict(self._tenant_counts)

    async def enqueue(self, item: QueueItem) -> bool:
        async with self._lock:
            current_total = sum(self._tenant_counts.values())
            if current_total >= self._maxsize:
                if not self._all_items:
                    return False
                worst = max(self._all_items, key=lambda x: x.sort_key)
                if item.sort_key < worst.sort_key:
                    self._all_items.remove(worst)
                    self._tenant_counts[worst.tenant_id] = max(
                        0, self._tenant_counts.get(worst.tenant_id, 1) - 1
                    )
                    QUEUE_DEPTH.labels(tenant_id=worst.tenant_id).set(
                        self._tenant_counts.get(worst.tenant_id, 0)
                    )
                    if not worst.future.done():
                        worst.future.set_exception(
                            HTTPException(status_code=503, detail="Request preempted by higher-priority tenant")
                        )
                else:
                    return False

            self._all_items.append(item)
            self._tenant_counts[item.tenant_id] = self._tenant_counts.get(item.tenant_id, 0) + 1
            QUEUE_DEPTH.labels(tenant_id=item.tenant_id).set(self._tenant_counts[item.tenant_id])
            await self._queue.put(item)
            return True

    async def dequeue(self) -> QueueItem:
        item = await self._queue.get()
        async with self._lock:
            if item in self._all_items:
                self._all_items.remove(item)
            self._tenant_counts[item.tenant_id] = max(
                0, self._tenant_counts.get(item.tenant_id, 1) - 1
            )
            QUEUE_DEPTH.labels(tenant_id=item.tenant_id).set(
                self._tenant_counts.get(item.tenant_id, 0)
            )
        return item


# ---------------------------------------------------------------------------
# Inference worker
# ---------------------------------------------------------------------------

async def inference_worker(
    worker_id: int,
    queue: WeightedFairQueue,
    http_client: httpx.AsyncClient,
):
    while True:
        item = await queue.dequeue()
        if item.future.done():
            continue

        start = time.time()
        tenant_id = item.tenant_id
        model = item.model
        status = "ok"

        try:
            payload = {
                "model": model,
                "prompt": item.request_body.get("prompt", ""),
                "stream": False,
            }
            for key in ("temperature", "max_tokens", "top_p", "top_k", "stop"):
                if key in item.request_body:
                    if key == "max_tokens":
                        payload["num_predict"] = item.request_body[key]
                    else:
                        payload[key] = item.request_body[key]

            resp = await http_client.post(
                f"{OLLAMA_BASE}/api/generate", json=payload, timeout=120.0,
            )
            resp.raise_for_status()
            data = resp.json()

            tokens = data.get("eval_count", len(data.get("response", "").split()))
            TOKENS_GENERATED.labels(tenant_id=tenant_id, model=model).inc(tokens)

            result = {
                "tenant_id": tenant_id,
                "model": model,
                "response": data.get("response", ""),
                "tokens": tokens,
                "latency": round(time.time() - start, 3),
                "done": data.get("done", True),
            }
            if not item.future.done():
                item.future.set_result(result)

        except httpx.HTTPStatusError as exc:
            status = "error"
            if not item.future.done():
                item.future.set_exception(
                    HTTPException(status_code=502, detail=f"Ollama returned {exc.response.status_code}")
                )
        except httpx.ConnectError:
            status = "error"
            if not item.future.done():
                item.future.set_exception(
                    HTTPException(status_code=502, detail="Cannot connect to Ollama")
                )
        except Exception as exc:
            status = "error"
            if not item.future.done():
                item.future.set_exception(HTTPException(status_code=500, detail=str(exc)))
        finally:
            elapsed = time.time() - start
            tier = "unknown"
            for t in tenants_by_key.values():
                if t.id == tenant_id:
                    tier = t.tier
                    t.total_requests += 1
                    if status == "error":
                        t.total_errors += 1
                    else:
                        t.total_tokens += result.get("tokens", 0) if status == "ok" else 0
                    break
            REQUEST_COUNT.labels(tenant_id=tenant_id, tier=tier, model=model, status=status).inc()
            REQUEST_LATENCY.labels(tenant_id=tenant_id, tier=tier).observe(elapsed)


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

tenants_by_key: dict[str, Tenant] = {}
tenants_by_id: dict[str, Tenant] = {}
redis_client: redis.Redis | None = None
rate_limiter: SlidingWindowRateLimiter | None = None
fair_queue: WeightedFairQueue | None = None
http_client: httpx.AsyncClient | None = None
proxy_client: httpx.AsyncClient | None = None
workers: list[asyncio.Task] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tenants_by_key, tenants_by_id
    global redis_client, rate_limiter, fair_queue, http_client, proxy_client, workers

    tenants_by_key = load_tenants()
    tenants_by_id = {t.id: t for t in tenants_by_key.values()}

    redis_client = redis.from_url(REDIS_URL, decode_responses=True)
    await redis_client.ping()
    rate_limiter = SlidingWindowRateLimiter(redis_client)

    fair_queue = WeightedFairQueue(maxsize=MAX_QUEUE_SIZE)
    http_client = httpx.AsyncClient()
    proxy_client = httpx.AsyncClient(timeout=120.0)
    for i in range(WORKER_COUNT):
        task = asyncio.create_task(inference_worker(i, fair_queue, http_client))
        workers.append(task)

    yield

    for task in workers:
        task.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    await http_client.aclose()
    await proxy_client.aclose()
    await redis_client.aclose()


app = FastAPI(
    title="AI Inference Platform — Gateway",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

def get_tenant(request: Request) -> Tenant:
    api_key = request.headers.get("X-API-Key")
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    tenant = tenants_by_key.get(api_key)
    if not tenant:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return tenant


# ---------------------------------------------------------------------------
# Core endpoints (kept from 03.33)
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    redis_ok = False
    try:
        if redis_client:
            await redis_client.ping()
            redis_ok = True
    except Exception:
        pass
    return {
        "status": "healthy" if redis_ok else "degraded",
        "redis": "connected" if redis_ok else "disconnected",
        "tenants_loaded": len(tenants_by_key),
        "workers": len(workers),
    }


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(
        generate_latest(prom_registry),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/v1/tenants")
async def list_tenants(request: Request):
    return {
        "tenants": [
            {
                "id": t.id, "tier": t.tier, "rate_limit": t.rate_limit,
                "priority": t.priority, "model": t.model or DEFAULT_MODEL,
                "total_requests": t.total_requests,
                "total_tokens": t.total_tokens,
                "total_errors": t.total_errors,
            }
            for t in tenants_by_id.values()
        ]
    }


@app.get("/v1/tenants/{tenant_id}/usage")
async def tenant_usage(tenant_id: str):
    tenant = tenants_by_id.get(tenant_id)
    if not tenant:
        raise HTTPException(status_code=404, detail=f"Tenant '{tenant_id}' not found")

    current_window_count = 0
    if redis_client:
        key = f"ratelimit:{tenant_id}"
        now = time.time()
        try:
            await redis_client.zremrangebyscore(key, "-inf", now - 60)
            current_window_count = await redis_client.zcard(key)
        except Exception:
            pass

    queue_counts = fair_queue.tenant_counts if fair_queue else {}
    return {
        "tenant_id": tenant.id, "tier": tenant.tier,
        "model": tenant.model or DEFAULT_MODEL,
        "rate_limit": tenant.rate_limit,
        "current_window_usage": current_window_count,
        "queue_depth": queue_counts.get(tenant.id, 0),
        "total_requests": tenant.total_requests,
        "total_tokens": tenant.total_tokens,
        "total_errors": tenant.total_errors,
        "estimated_cost": round(tenant.total_tokens * 0.00001, 6),
    }


@app.post("/v1/completions")
async def completions(request: Request):
    tenant = get_tenant(request)

    allowed, retry_after = await rate_limiter.is_allowed(tenant.id, tenant.rate_limit)
    if not allowed:
        RATE_LIMIT_HITS.labels(tenant_id=tenant.id).inc()
        return JSONResponse(
            status_code=429,
            content={
                "error": "rate_limit_exceeded",
                "detail": f"Rate limit of {tenant.rate_limit} req/min exceeded",
                "retry_after": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if "prompt" not in body:
        raise HTTPException(status_code=400, detail="Missing 'prompt' field")

    model = tenant.model or body.get("model", DEFAULT_MODEL)

    loop = asyncio.get_event_loop()
    future: asyncio.Future[dict[str, Any]] = loop.create_future()
    sort_key = -tenant.priority + (time.time() / 1e12)

    item = QueueItem(
        sort_key=sort_key, tenant_id=tenant.id,
        request_body=body, model=model,
        future=future, enqueue_time=time.time(),
    )

    enqueued = await fair_queue.enqueue(item)
    if not enqueued:
        raise HTTPException(status_code=503, detail="Queue is full")

    try:
        result = await asyncio.wait_for(future, timeout=120.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Inference timed out")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return result


# ---------------------------------------------------------------------------
# Platform health (aggregated)
# ---------------------------------------------------------------------------

@app.get("/v1/platform/health")
async def platform_health():
    """Check health of all downstream services."""
    results: dict[str, Any] = {}
    for svc_name, svc_url in SERVICE_MAP.items():
        try:
            resp = await proxy_client.get(f"{svc_url}/health", timeout=5.0)
            results[svc_name] = {"status": "healthy", "code": resp.status_code}
        except Exception as e:
            results[svc_name] = {"status": "unhealthy", "error": str(e)}

    # Check Ollama via Traefik
    try:
        resp = await proxy_client.get(f"{OLLAMA_BASE}/", timeout=5.0)
        results["inference_pool"] = {"status": "healthy", "code": resp.status_code}
    except Exception as e:
        results["inference_pool"] = {"status": "unhealthy", "error": str(e)}

    all_healthy = all(r.get("status") == "healthy" for r in results.values())
    return {
        "status": "healthy" if all_healthy else "degraded",
        "services": results,
    }


# ---------------------------------------------------------------------------
# Reverse-proxy to downstream services
# ---------------------------------------------------------------------------

@app.api_route("/v1/{service}/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_to_service(service: str, path: str, request: Request):
    """Route requests to downstream services with auth + rate limiting."""
    # Skip services handled by dedicated endpoints
    if service in ("completions", "tenants", "platform"):
        raise HTTPException(status_code=404, detail=f"Use the dedicated /v1/{service} endpoint")

    target_base = SERVICE_MAP.get(service)
    if not target_base:
        raise HTTPException(status_code=404, detail=f"Unknown service: {service}")

    tenant = get_tenant(request)

    allowed, retry_after = await rate_limiter.is_allowed(tenant.id, tenant.rate_limit)
    if not allowed:
        RATE_LIMIT_HITS.labels(tenant_id=tenant.id).inc()
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limit_exceeded", "retry_after": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    target_url = f"{target_base}/{path}"
    if request.url.query:
        target_url += f"?{request.url.query}"

    body = await request.body()

    # Filter headers (don't forward host or api-key to downstream)
    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "x-api-key", "content-length")
    }

    try:
        resp = await proxy_client.request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body,
        )
        PROXY_REQUESTS.labels(service=service, method=request.method, status="ok").inc()
        tenant.total_requests += 1

        # Pass through response headers except transfer-encoding
        resp_headers = {
            k: v for k, v in resp.headers.items()
            if k.lower() not in ("transfer-encoding", "content-encoding", "content-length")
        }

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=resp_headers,
            media_type=resp.headers.get("content-type"),
        )
    except httpx.ConnectError:
        PROXY_REQUESTS.labels(service=service, method=request.method, status="error").inc()
        tenant.total_errors += 1
        raise HTTPException(status_code=502, detail=f"Cannot connect to {service} service")
    except httpx.TimeoutException:
        PROXY_REQUESTS.labels(service=service, method=request.method, status="error").inc()
        tenant.total_errors += 1
        raise HTTPException(status_code=504, detail=f"Timeout connecting to {service} service")
    except Exception as e:
        PROXY_REQUESTS.labels(service=service, method=request.method, status="error").inc()
        tenant.total_errors += 1
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Cost Dashboard
# ---------------------------------------------------------------------------

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Inference Platform — Dashboard</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f172a; color: #e2e8f0; padding: 2rem; }
  h1 { text-align: center; margin-bottom: 0.5rem; font-size: 1.8rem; color: #38bdf8; }
  .subtitle { text-align: center; color: #64748b; margin-bottom: 2rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
          gap: 1.5rem; max-width: 1200px; margin: 0 auto; }
  .card { background: #1e293b; border-radius: 12px; padding: 1.5rem;
          border: 1px solid #334155; }
  .card h2 { font-size: 1.2rem; margin-bottom: 0.5rem; }
  .tier { display: inline-block; padding: 2px 10px; border-radius: 9999px;
          font-size: 0.75rem; font-weight: 600; margin-bottom: 1rem; }
  .tier.premium { background: #f59e0b22; color: #fbbf24; border: 1px solid #f59e0b44; }
  .tier.standard { background: #3b82f622; color: #60a5fa; border: 1px solid #3b82f644; }
  .tier.basic { background: #6b728022; color: #9ca3af; border: 1px solid #6b728044; }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-bottom: 1rem; }
  .stat { background: #0f172a; padding: 0.75rem; border-radius: 8px; }
  .stat-label { font-size: 0.7rem; text-transform: uppercase; color: #94a3b8; }
  .stat-value { font-size: 1.3rem; font-weight: 700; margin-top: 0.25rem; }
  .bar-container { margin-top: 0.75rem; }
  .bar-label { font-size: 0.75rem; color: #94a3b8; margin-bottom: 4px;
               display: flex; justify-content: space-between; }
  .bar-bg { background: #0f172a; height: 8px; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; }
  .bar-fill.premium { background: linear-gradient(90deg, #f59e0b, #ef4444); }
  .bar-fill.standard { background: linear-gradient(90deg, #3b82f6, #8b5cf6); }
  .bar-fill.basic { background: linear-gradient(90deg, #6b7280, #9ca3af); }
  .actions { display: flex; gap: 1rem; justify-content: center; margin-top: 2rem; }
  .btn { padding: 0.6rem 2rem; border: none; border-radius: 8px;
         font-weight: 600; cursor: pointer; font-size: 0.9rem; }
  .btn-primary { background: #38bdf8; color: #0f172a; }
  .btn-primary:hover { background: #7dd3fc; }
  .btn-secondary { background: #334155; color: #e2e8f0; }
  .btn-secondary:hover { background: #475569; }
</style>
</head>
<body>
<h1>AI Inference Platform</h1>
<p class="subtitle">Tenant Cost Attribution Dashboard</p>
<div class="grid" id="grid"></div>
<div class="actions">
  <button class="btn btn-primary" onclick="loadData()">Refresh</button>
  <button class="btn btn-secondary" onclick="window.open('/v1/platform/health','_blank')">Platform Health</button>
</div>
<script>
async function loadData() {
  const resp = await fetch('/v1/tenants');
  const data = await resp.json();
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  const maxTokens = Math.max(...data.tenants.map(t => t.total_tokens), 1);
  const maxReqs = Math.max(...data.tenants.map(t => t.total_requests), 1);
  for (const t of data.tenants) {
    const cost = (t.total_tokens * 0.00001).toFixed(6);
    const tokenPct = ((t.total_tokens / maxTokens) * 100).toFixed(1);
    const reqPct = ((t.total_requests / maxReqs) * 100).toFixed(1);
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <h2>${t.id}</h2>
      <span class="tier ${t.tier}">${t.tier.toUpperCase()}</span>
      <div class="stats">
        <div class="stat"><div class="stat-label">Requests</div><div class="stat-value">${t.total_requests}</div></div>
        <div class="stat"><div class="stat-label">Tokens</div><div class="stat-value">${t.total_tokens.toLocaleString()}</div></div>
        <div class="stat"><div class="stat-label">Errors</div><div class="stat-value">${t.total_errors}</div></div>
        <div class="stat"><div class="stat-label">Est. Cost</div><div class="stat-value">$${cost}</div></div>
      </div>
      <div class="bar-container">
        <div class="bar-label"><span>Tokens</span><span>${t.total_tokens.toLocaleString()}</span></div>
        <div class="bar-bg"><div class="bar-fill ${t.tier}" style="width:${tokenPct}%"></div></div>
      </div>
      <div class="bar-container">
        <div class="bar-label"><span>Requests</span><span>${t.total_requests}</span></div>
        <div class="bar-bg"><div class="bar-fill ${t.tier}" style="width:${reqPct}%"></div></div>
      </div>`;
    grid.appendChild(card);
  }
}
loadData();
</script>
</body>
</html>"""


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    return HTMLResponse(content=DASHBOARD_HTML)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
