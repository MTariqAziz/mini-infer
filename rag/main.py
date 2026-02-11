"""
Production RAG Service (Platform Service)
Adapted from Project 04.03. Changes: port 8002, env-configurable paths, /metrics, /health.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from prometheus_client import CollectorRegistry, Counter, Histogram, Gauge, generate_latest
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SAMPLE_DOCS_DIR = Path(__file__).parent / "sample_docs"
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", Path(__file__).parent / "chroma_db"))
EVAL_DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
FEEDBACK_DB_PATH = Path(os.environ.get("FEEDBACK_DB_PATH", Path(__file__).parent / "feedback.db"))

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "smollm2:360m")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "ai_history": ["artificial intelligence", "ai", "turing", "dartmouth", "deep learning", "neural network"],
    "ml_basics": ["machine learning", "supervised", "unsupervised", "reinforcement", "regression", "classification"],
    "python": ["python", "decorator", "class", "function", "pip", "venv", "type hint", "generator"],
}

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------

prom_registry = CollectorRegistry()
RAG_QUERIES = Counter("rag_queries_total", "Total RAG queries", ["mode"], registry=prom_registry)
RAG_INGESTIONS = Counter("rag_ingestions_total", "Total document ingestions", registry=prom_registry)
RAG_QUERY_LATENCY = Histogram("rag_query_latency_seconds", "RAG query latency", ["mode"], registry=prom_registry)
RAG_DOCUMENTS = Gauge("rag_documents_total", "Total ingested documents", registry=prom_registry)
RAG_FEEDBACK = Counter("rag_feedback_total", "Total feedback submissions", ["sentiment"], registry=prom_registry)

# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class IngestResponse(BaseModel):
    status: str
    documents_ingested: int
    total_chunks: int

class QueryRequest(BaseModel):
    query: str
    mode: str = Field(default="baseline", pattern="^(baseline|hyde|multiquery)$")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    filters: dict[str, Any] | None = None

class Source(BaseModel):
    content: str
    source: str
    category: str
    chunk_index: int
    score: float

class QueryResponse(BaseModel):
    query_id: str
    query: str
    mode: str
    answer: str
    sources: list[Source]
    retrieval_time_ms: float

class DocumentInfo(BaseModel):
    source: str
    category: str
    chunk_count: int

class EvalRequest(BaseModel):
    modes: list[str] = Field(default=["baseline", "hyde", "multiquery"])
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)

class FeedbackRequest(BaseModel):
    query_id: str
    thumbs_up: bool
    comment: str = ""

class FeedbackStats(BaseModel):
    total_feedback: int
    thumbs_up: int
    thumbs_down: int
    approval_rate: float
    recent_comments: list[dict[str, Any]]

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(title="RAG Service", version="1.0.0")

_embeddings: HuggingFaceEmbeddings | None = None

def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings

_chroma_client: chromadb.PersistentClient | None = None
_collection: chromadb.Collection | None = None

def get_chroma_collection() -> chromadb.Collection:
    global _chroma_client, _collection
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if _collection is None:
        _collection = _chroma_client.get_or_create_collection(name="rag_documents", metadata={"hnsw:space": "cosine"})
    return _collection

# ---------------------------------------------------------------------------
# Feedback DB
# ---------------------------------------------------------------------------

def _init_feedback_db() -> None:
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id TEXT NOT NULL,
            thumbs_up BOOLEAN NOT NULL,
            comment TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

_init_feedback_db()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_category(text: str) -> str:
    text_lower = text.lower()
    scores: dict[str, int] = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        scores[cat] = sum(1 for kw in keywords if kw in text_lower)
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "general"

def _chunk_document(file_path: Path) -> list[dict[str, Any]]:
    text = file_path.read_text(encoding="utf-8")
    category = _detect_category(text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len, separators=["\n\n", "\n", ". ", " ", ""])
    chunks = splitter.split_text(text)
    return [{"text": chunk, "metadata": {"source": file_path.name, "category": category, "date": datetime.now().isoformat()[:10], "chunk_index": i}} for i, chunk in enumerate(chunks)]

async def _call_ollama(prompt: str, max_tokens: int = 300) -> str:
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "options": {"num_predict": max_tokens, "temperature": 0.7}})
            resp.raise_for_status()
            return resp.json()["response"].strip()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {e}")

def _embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embeddings().embed_documents(texts)

def _embed_query(text: str) -> list[float]:
    return get_embeddings().embed_query(text)

def _build_where_clause(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    conditions: list[dict[str, Any]] = []
    if "source" in filters:
        conditions.append({"source": {"$eq": filters["source"]}})
    if "category" in filters:
        conditions.append({"category": {"$eq": filters["category"]}})
    if "date_from" in filters:
        conditions.append({"date": {"$gte": filters["date_from"]}})
    if "date_to" in filters:
        conditions.append({"date": {"$lte": filters["date_to"]}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}

def _query_collection(query_embedding: list[float], top_k: int, where: dict[str, Any] | None = None) -> list[Source]:
    collection = get_chroma_collection()
    kwargs: dict[str, Any] = {"query_embeddings": [query_embedding], "n_results": top_k, "include": ["documents", "metadatas", "distances"]}
    if where:
        kwargs["where"] = where
    results = collection.query(**kwargs)
    sources: list[Source] = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            sources.append(Source(content=doc, source=meta.get("source", ""), category=meta.get("category", ""), chunk_index=meta.get("chunk_index", 0), score=round(1.0 - dist, 4)))
    return sources

async def _generate_answer(query: str, context_chunks: list[Source]) -> str:
    if not context_chunks:
        return "No relevant documents found."
    context = "\n\n---\n\n".join(s.content for s in context_chunks[:3])
    prompt = f"Based on the following context, answer the question concisely.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    return await _call_ollama(prompt, max_tokens=200)

# ---------------------------------------------------------------------------
# Retrieval Modes
# ---------------------------------------------------------------------------

async def _retrieve_baseline(query: str, top_k: int, where: dict[str, Any] | None) -> list[Source]:
    return _query_collection(_embed_query(query), top_k, where)

async def _retrieve_hyde(query: str, top_k: int, where: dict[str, Any] | None) -> list[Source]:
    hyde_prompt = f"Write a short passage that would answer: {query}\n\nPassage:"
    hypothetical = await _call_ollama(hyde_prompt, max_tokens=150)
    return _query_collection(_embed_query(hypothetical), top_k, where)

async def _retrieve_multiquery(query: str, top_k: int, where: dict[str, Any] | None) -> list[Source]:
    prompt = f"Generate 3 reformulations of: {query}\nOutput one per line, numbered 1-3.\n\nReformulations:"
    text = await _call_ollama(prompt, max_tokens=200)
    queries = [query]
    for line in text.split("\n"):
        cleaned = line.strip().lstrip("0123456789.)- ").strip()
        if cleaned and len(cleaned) > 10:
            queries.append(cleaned)
    queries = queries[:4]
    seen: set[str] = set()
    merged: list[Source] = []
    for q in queries:
        for src in _query_collection(_embed_query(q), top_k, where):
            uid = f"{src.source}:{src.chunk_index}"
            if uid not in seen:
                seen.add(uid)
                merged.append(src)
    merged.sort(key=lambda s: s.score, reverse=True)
    return merged[:top_k]

RETRIEVAL_MODES = {"baseline": _retrieve_baseline, "hyde": _retrieve_hyde, "multiquery": _retrieve_multiquery}

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "ollama_url": OLLAMA_BASE_URL, "model": OLLAMA_MODEL}

@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(prom_registry), media_type="text/plain; version=0.0.4; charset=utf-8")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents():
    if not SAMPLE_DOCS_DIR.exists():
        raise HTTPException(status_code=404, detail="sample_docs/ directory not found")
    doc_files = list(SAMPLE_DOCS_DIR.glob("*.txt"))
    if not doc_files:
        raise HTTPException(status_code=404, detail="No .txt files found")
    collection = get_chroma_collection()
    all_chunks: list[dict[str, Any]] = []
    for fpath in doc_files:
        all_chunks.extend(_chunk_document(fpath))
    if not all_chunks:
        raise HTTPException(status_code=400, detail="No chunks generated")
    texts = [c["text"] for c in all_chunks]
    embeddings = _embed_texts(texts)
    ids = [f"{c['metadata']['source']}_{c['metadata']['chunk_index']}" for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    RAG_INGESTIONS.inc()
    RAG_DOCUMENTS.set(collection.count())
    return IngestResponse(status="success", documents_ingested=len(doc_files), total_chunks=len(all_chunks))

@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    import time
    collection = get_chroma_collection()
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested. Call POST /ingest first.")
    where = _build_where_clause(req.filters)
    retriever = RETRIEVAL_MODES.get(req.mode)
    if not retriever:
        raise HTTPException(status_code=400, detail=f"Unknown mode: {req.mode}")
    start = time.perf_counter()
    sources = await retriever(req.query, req.top_k, where)
    retrieval_ms = (time.perf_counter() - start) * 1000
    answer = await _generate_answer(req.query, sources)
    RAG_QUERIES.labels(mode=req.mode).inc()
    RAG_QUERY_LATENCY.labels(mode=req.mode).observe(retrieval_ms / 1000)
    return QueryResponse(query_id=str(uuid.uuid4()), query=req.query, mode=req.mode, answer=answer, sources=sources, retrieval_time_ms=round(retrieval_ms, 2))

@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []
    all_data = collection.get(include=["metadatas"])
    doc_stats: dict[str, dict[str, Any]] = {}
    for meta in all_data["metadatas"]:
        source = meta.get("source", "unknown")
        if source not in doc_stats:
            doc_stats[source] = {"source": source, "category": meta.get("category", ""), "chunk_count": 0}
        doc_stats[source]["chunk_count"] += 1
    return [DocumentInfo(**info) for info in doc_stats.values()]

@app.post("/evaluate")
async def run_evaluation(req: EvalRequest):
    if not EVAL_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="eval_dataset.json not found")
    collection = get_chroma_collection()
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested.")
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        eval_data = json.load(f)
    results: dict[str, Any] = {}
    for mode in req.modes:
        retriever = RETRIEVAL_MODES.get(mode)
        if not retriever:
            continue
        mode_results = {"retrieval_recall_at_k": [], "context_precision": [], "faithfulness": [], "questions_evaluated": 0}
        for item in eval_data:
            try:
                sources = await retriever(item["question"], req.top_k, None)
            except Exception:
                continue
            retrieved_sources = {s.source for s in sources}
            relevant_set = set(item.get("relevant_docs", []))
            recall = len(retrieved_sources & relevant_set) / len(relevant_set) if relevant_set else 0.0
            precision = sum(1 for s in sources if s.source in relevant_set) / len(sources) if sources else 0.0
            mode_results["retrieval_recall_at_k"].append(recall)
            mode_results["context_precision"].append(precision)
            mode_results["questions_evaluated"] += 1
        n = mode_results["questions_evaluated"]
        if n > 0:
            results[mode] = {
                "questions_evaluated": n,
                "retrieval_recall_at_k": round(sum(mode_results["retrieval_recall_at_k"]) / n, 4),
                "context_precision": round(sum(mode_results["context_precision"]) / n, 4),
            }
    return {"evaluation_results": results}

@app.get("/results")
async def get_ab_results():
    if not EVAL_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="eval_dataset.json not found")
    collection = get_chroma_collection()
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested.")
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        eval_data = json.load(f)
    import time
    results: dict[str, dict[str, Any]] = {}
    for mode_name, retriever in RETRIEVAL_MODES.items():
        recall_scores, latencies = [], []
        for item in eval_data:
            start = time.perf_counter()
            try:
                sources = await retriever(item["question"], DEFAULT_TOP_K, None)
            except Exception:
                continue
            latencies.append((time.perf_counter() - start) * 1000)
            relevant_set = set(item.get("relevant_docs", []))
            if relevant_set:
                recall_scores.append(len({s.source for s in sources} & relevant_set) / len(relevant_set))
        if recall_scores:
            results[mode_name] = {"questions": len(recall_scores), "avg_recall": round(sum(recall_scores) / len(recall_scores), 4), "avg_latency_ms": round(sum(latencies) / len(latencies), 2)}
    winner = max(results, key=lambda m: results[m].get("avg_recall", 0)) if results else "N/A"
    return {"ab_test_results": results, "winner_by_recall": winner}

@app.post("/feedback")
async def submit_feedback(req: FeedbackRequest):
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    conn.execute("INSERT INTO feedback (query_id, thumbs_up, comment, created_at) VALUES (?, ?, ?, ?)", (req.query_id, req.thumbs_up, req.comment, datetime.now().isoformat()))
    conn.commit()
    conn.close()
    RAG_FEEDBACK.labels(sentiment="positive" if req.thumbs_up else "negative").inc()
    return {"status": "feedback recorded", "query_id": req.query_id}

@app.get("/feedback/stats", response_model=FeedbackStats)
async def get_feedback_stats():
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    conn.row_factory = sqlite3.Row
    total = conn.execute("SELECT COUNT(*) as cnt FROM feedback").fetchone()["cnt"]
    up = conn.execute("SELECT COUNT(*) as cnt FROM feedback WHERE thumbs_up = 1").fetchone()["cnt"]
    recent = conn.execute("SELECT query_id, thumbs_up, comment, created_at FROM feedback ORDER BY created_at DESC LIMIT 10").fetchall()
    conn.close()
    return FeedbackStats(total_feedback=total, thumbs_up=up, thumbs_down=total - up, approval_rate=round(up / total, 4) if total > 0 else 0.0, recent_comments=[dict(r) for r in recent])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
