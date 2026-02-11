# Architecture

```mermaid
graph TB
    Client["Client / CLI<br/>(Bun + Commander)"]

    subgraph Docker Compose
        GW["API Gateway<br/>:8000<br/>(FastAPI + Redis)"]
        Redis["Redis<br/>:6379"]

        subgraph Inference Pool
            Traefik["Traefik LB<br/>:8080<br/>(P2C Strategy)"]
            Ollama1["Ollama 1<br/>:11434"]
            Ollama2["Ollama 2<br/>:11434"]
        end

        Registry["Model Registry<br/>:8001<br/>(SQLite + Artifacts)"]
        RAG["RAG Service<br/>:8002<br/>(ChromaDB + HuggingFace)"]
        FT["Fine-Tuning Service<br/>:8003<br/>(LoRA + PEFT)"]
        Agent["Agent Runtime<br/>:8004<br/>(ReAct + Multi-Agent)"]

        subgraph Observability
            Prom["Prometheus<br/>:9090"]
            Grafana["Grafana<br/>:3000"]
        end
    end

    Client -->|"HTTP + X-API-Key"| GW
    GW -->|"Rate limit"| Redis
    GW -->|"/v1/completions"| Traefik
    GW -->|"/v1/registry/*"| Registry
    GW -->|"/v1/rag/*"| RAG
    GW -->|"/v1/finetune/*"| FT
    GW -->|"/v1/agent/*"| Agent

    Traefik --> Ollama1
    Traefik --> Ollama2

    RAG -->|"LLM calls"| Traefik
    FT -->|"Model access"| Traefik
    Agent -->|"LLM calls"| Traefik

    Prom -->|"Scrape /metrics"| GW
    Prom -->|"Scrape"| Registry
    Prom -->|"Scrape"| RAG
    Prom -->|"Scrape"| FT
    Prom -->|"Scrape"| Agent
    Grafana --> Prom
```

## Service Map

| Service | Port | Source Project | Description |
|---------|------|---------------|-------------|
| API Gateway | 8000 | 03.03 | Multi-tenant auth, rate limiting, request queuing, reverse proxy |
| Model Registry | 8001 | 05.01 | Model CRUD, versioning, stage promotion, lineage |
| RAG Service | 8002 | 04.03 | Document ingestion, HyDE/multi-query retrieval, evaluation |
| Fine-Tuning | 8003 | 02.03 | LoRA fine-tuning job management (submit/track/cancel) |
| Agent Runtime | 8004 | 04.01+04.02 | ReAct agent + multi-agent orchestrator |
| Traefik | 8080 | 02.01 | Load balancer for Ollama pool (P2C strategy) |
| Prometheus | 9090 | 01.02.a | Metrics collection from all services |
| Grafana | 3000 | 01.02.a | Dashboards and visualization |
| Redis | 6379 | — | Rate limiting and queue backend |

## Request Flow

1. CLI sends HTTP request with `X-API-Key` header to Gateway (:8000)
2. Gateway authenticates tenant, checks rate limits (Redis-backed sliding window)
3. For `/v1/completions`: request enters weighted fair queue, workers forward to Traefik → Ollama pool
4. For other paths: Gateway reverse-proxies to the target microservice
5. Prometheus scrapes `/metrics` from all services every 15s
6. Grafana renders dashboards from Prometheus data
