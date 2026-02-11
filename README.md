# MINI INFER - AI Inference Platform (Capstone)

![](./architecture.svg)

A unified platform integrating different aspects of an AI Inference Suite into a single Docker Compose deployment with a CLI interface.




## Quick Start

```bash
# Start the platform
docker compose up -d

# Install CLI dependencies
cd cli && bun install

# Check all services
bun run cli -- status

# Run an inference
bun run cli -- completions "Explain transformers in one sentence"
```

## Services

| Service | Port | Endpoint |
|---------|------|----------|
| API Gateway | 8000 | http://localhost:8000 |
| Model Registry | 8001 | via gateway `/v1/registry/*` |
| RAG Service | 8002 | via gateway `/v1/rag/*` |
| Fine-Tuning | 8003 | via gateway `/v1/finetune/*` |
| Agent Runtime | 8004 | via gateway `/v1/agent/*` |
| Traefik Dashboard | 8080 | http://localhost:8080 |
| Prometheus | 9090 | http://localhost:9090 |
| Grafana | 3000 | http://localhost:3000 |

## CLI Usage

```bash
cd cli && bun install

# Health check
bun run cli -- status

# Inference
bun run cli -- completions "Hello world"
bun run cli -- completions --stream "Tell me a joke"

# Model Registry
bun run cli -- registry list
bun run cli -- registry create my-model --description "Test model"
bun run cli -- registry upload my-model ./model.bin --version 1.0.0
bun run cli -- registry promote my-model 1.0.0 production

# RAG
bun run cli -- rag ingest ./rag/sample_docs
bun run cli -- rag query "What is machine learning?"
bun run cli -- rag query "Explain AI" --mode hyde
bun run cli -- rag evaluate

# Fine-Tuning
bun run cli -- finetune submit --model smollm2:360m --dataset sample_data.jsonl
bun run cli -- finetune list
bun run cli -- finetune status <job-id> --logs

# Agent
bun run cli -- agent react "What is 42 * 17?"
bun run cli -- agent multi "Research and write about quantum computing"
bun run cli -- agent tools
```

## Architecture

See [architecture.md](architecture.md) for the full Mermaid diagram and service map.

## Configuration

Environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `smollm2:360m` | Default inference model |

Gateway options:

```bash
bun run cli -- --gateway http://custom:8000 --api-key my-key status
```

Default tenants (defined in `gateway/tenants.yaml`):
- `key-a-xxx` — Tenant A (tier: gold, 100 req/min)
- `key-b-xxx` — Tenant B (tier: silver, 50 req/min)
- `key-c-xxx` — Tenant C (tier: bronze, 20 req/min)

## IaC

Terraform (LocalStack) and Ansible configs in `iac/`:

```bash
# Terraform (requires LocalStack running)
cd iac/terraform && terraform init && terraform plan

# Ansible
cd iac/ansible && ansible-playbook -i inventory playbook.yaml
```

## Observability

- **Prometheus** scrapes all 5 services every 15 seconds
- **Grafana** auto-provisions with the platform dashboard (admin/admin)
- Dashboard panels: request rates, latency percentiles, rate limits, tokens, queue depth, registry stats, RAG queries, fine-tuning jobs, agent executions

## Project Sources

| Component | Adapted From |
|-----------|-------------|
| API Gateway | Project 3.3 (Multi-Tenant Inference Router) |
| Model Registry | Project 5.1 (Model Registry & Versioning) |
| RAG Service | Project 4.3 (Production RAG Pipeline) |
| Fine-Tuning | Project 2.3 (LoRA Fine-Tuning Pipeline) |
| Agent Runtime | Project 4.1 (ReAct Agent) + 4.2 (Multi-Agent) |
| Inference Pool | Project 2.1 (Ollama + Traefik LB) |
| Observability | Project 1.2.a (Prometheus + Grafana) |
| IaC | Project 3.2 (Terraform + Ansible) |
| CLI | New (Bun + Commander.js) |
