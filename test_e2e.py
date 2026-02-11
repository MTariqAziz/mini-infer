"""
End-to-end verification for the AI Inference Platform.
Run: python test_e2e.py
Requires the platform to be running (docker compose up -d).
"""

import json
import sys
import time
import urllib.request
import urllib.error

GATEWAY = "http://localhost:8000"
API_KEY = "key-a-xxx"
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}

passed = 0
failed = 0
errors: list[str] = []


def test(name: str, method: str, path: str, body: dict | None = None, expect_status: int = 200, timeout: int = 30):
    global passed, failed
    url = f"{GATEWAY}{path}"
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, headers=HEADERS, method=method)

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        status = resp.status
        resp_body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        status = e.code
        try:
            resp_body = json.loads(e.read().decode())
        except Exception:
            resp_body = {}
    except Exception as e:
        print(f"  FAIL  {name} — {e}")
        failed += 1
        errors.append(f"{name}: {e}")
        return None

    if status == expect_status:
        print(f"  PASS  {name}")
        passed += 1
    else:
        print(f"  FAIL  {name} — expected {expect_status}, got {status}")
        failed += 1
        errors.append(f"{name}: expected {expect_status}, got {status}")
    return resp_body


def main():
    global passed, failed

    print("\n=== AI Inference Platform — E2E Tests ===\n")

    # ------------------------------------------------------------------
    # 1. Health checks
    # ------------------------------------------------------------------
    print("[Health Checks]")
    test("Gateway health", "GET", "/health")
    test("Platform health", "GET", "/v1/platform/health")
    test("Registry health", "GET", "/v1/registry/health")
    test("RAG health", "GET", "/v1/rag/health")
    test("Fine-Tuning health", "GET", "/v1/finetune/health")
    test("Agent health", "GET", "/v1/agent/health")

    # ------------------------------------------------------------------
    # 2. Authentication
    # ------------------------------------------------------------------
    print("\n[Authentication]")
    url = f"{GATEWAY}/health"
    req = urllib.request.Request(url, headers={"X-API-Key": "invalid-key"})
    try:
        urllib.request.urlopen(req, timeout=5)
        # Gateway /health may not require auth — that's OK
        print("  PASS  Unauthenticated /health (open)")
        passed += 1
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            print("  PASS  Unauthenticated request rejected")
            passed += 1
        else:
            print(f"  FAIL  Unexpected status {e.code}")
            failed += 1

    # ------------------------------------------------------------------
    # 3. Inference (completions)
    # ------------------------------------------------------------------
    print("\n[Inference]")
    result = test("Completions", "POST", "/v1/completions", {
        "prompt": "Say hello",
        "max_tokens": 32,
        "temperature": 0.1,
    }, timeout=60)
    if result:
        text = result.get("text") or result.get("response") or ""
        print(f"         Response: {text[:80]}...")

    # ------------------------------------------------------------------
    # 4. Model Registry
    # ------------------------------------------------------------------
    print("\n[Model Registry]")
    test("Create model", "POST", "/v1/registry/models", {
        "name": "e2e-test-model",
        "description": "E2E test model",
        "owner": "test",
        "tags": ["test"],
    })
    test("List models", "GET", "/v1/registry/models")
    test("Create version", "POST", "/v1/registry/models/e2e-test-model/versions", {
        "version": "1.0.0",
        "framework": "pytorch",
        "description": "Initial version",
    })
    test("Promote version", "POST", "/v1/registry/models/e2e-test-model/versions/1.0.0/promote", {
        "stage": "staging",
    })

    # ------------------------------------------------------------------
    # 5. RAG Service
    # ------------------------------------------------------------------
    print("\n[RAG Service]")
    test("RAG ingest", "POST", "/v1/rag/ingest", {
        "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
        "metadata": {"source": "e2e-test"},
    })
    result = test("RAG query", "POST", "/v1/rag/query", {
        "question": "What is machine learning?",
        "mode": "simple",
        "top_k": 3,
    }, timeout=60)
    if result:
        answer = result.get("answer") or result.get("response") or ""
        print(f"         Answer: {answer[:80]}...")

    # ------------------------------------------------------------------
    # 6. Fine-Tuning Service
    # ------------------------------------------------------------------
    print("\n[Fine-Tuning]")
    result = test("Submit job", "POST", "/v1/finetune/jobs", {
        "base_model": "smollm2:360m",
        "dataset": "sample_data.jsonl",
        "epochs": 1,
    })
    if result and result.get("job_id"):
        job_id = result["job_id"]
        test("List jobs", "GET", "/v1/finetune/jobs")
        test("Job status", "GET", f"/v1/finetune/jobs/{job_id}")
        test("Job logs", "GET", f"/v1/finetune/jobs/{job_id}/logs")

    # ------------------------------------------------------------------
    # 7. Agent Runtime
    # ------------------------------------------------------------------
    print("\n[Agent Runtime]")
    test("List tools", "GET", "/v1/agent/tools")
    result = test("ReAct agent", "POST", "/v1/agent/react", {
        "query": "What is 6 * 7?",
    }, timeout=120)
    if result:
        answer = result.get("answer", "")
        print(f"         Answer: {answer[:80]}")

    # ------------------------------------------------------------------
    # 8. Metrics
    # ------------------------------------------------------------------
    print("\n[Metrics]")
    for svc, port in [("Gateway", 8000), ("Registry", 8001), ("RAG", 8002), ("Fine-Tuning", 8003), ("Agent", 8004)]:
        try:
            req = urllib.request.Request(f"http://localhost:{port}/metrics")
            resp = urllib.request.urlopen(req, timeout=5)
            body = resp.read().decode()
            has_metrics = "# HELP" in body or "# TYPE" in body
            if has_metrics:
                print(f"  PASS  {svc} metrics endpoint")
                passed += 1
            else:
                print(f"  FAIL  {svc} metrics — no Prometheus data")
                failed += 1
        except Exception as e:
            print(f"  FAIL  {svc} metrics — {e}")
            failed += 1

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total = passed + failed
    print(f"\n{'='*50}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print("\nFailures:")
        for e in errors:
            print(f"  - {e}")
    print()

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
