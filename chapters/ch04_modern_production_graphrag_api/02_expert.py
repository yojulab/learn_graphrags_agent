"""Expert demo: FastAPI /v1/rag/query with cache, 32-hex trace & latency waterfall (TestClient)."""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_incidents, load_seed_triples_and_queries, save_output_json


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = 3


def create_app() -> tuple[FastAPI, list[dict[str, Any]]]:
    app = FastAPI(title="GraphRAG Production Lecture API")
    incidents = load_incidents()
    triples = load_seed_triples_and_queries()["triples"]
    cache: dict[str, dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "incidents": len(incidents), "triples": len(triples)}

    @app.post("/v1/rag/query")
    def query_rag(req: RAGQueryRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        norm_q = req.query.strip().lower()
        trace_id = hashlib.sha256(f"{norm_q}:{len(traces)}".encode("utf-8")).hexdigest()[:32]

        if norm_q in cache:
            cached = dict(cache[norm_q])
            cached["cache_hit"] = True
            cached["trace_id"] = trace_id
            cached["latency_waterfall_ms"] = {
                "cache_lookup_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                "vector_search_ms": 0.0,
                "graph_expand_ms": 0.0,
                "self_rag_verify_ms": 0.0,
            }
            traces.append({"trace_id": trace_id, "cache_hit": True, "query": req.query})
            return cached

        t_vec = time.perf_counter()
        matched = [
            d for d in incidents if any(tok in (d["service"] + " " + d["summary"]).lower() for tok in norm_q.split())
        ][: req.top_k] or incidents[: req.top_k]
        vec_ms = round((time.perf_counter() - t_vec) * 1000.0, 4)

        t_gr = time.perf_counter()
        seeds = {d["service"] for d in matched}
        expanded = [t for t in triples if t[0] in seeds]
        graph_ms = round((time.perf_counter() - t_gr) * 1000.0, 4)

        t_sr = time.perf_counter()
        supported = len(matched) > 0
        sr_ms = round((time.perf_counter() - t_sr) * 1000.0, 4)

        payload = {
            "query": req.query,
            "trace_id": trace_id,
            "cache_hit": False,
            "citations": [d["doc_id"] for d in matched],
            "graph_edges": expanded[:5],
            "self_rag_supported": supported,
            "latency_waterfall_ms": {
                "cache_lookup_ms": round((t_vec - t0) * 1000.0, 4),
                "vector_search_ms": vec_ms,
                "graph_expand_ms": graph_ms,
                "self_rag_verify_ms": sr_ms,
            },
        }
        cache[norm_q] = payload
        traces.append({"trace_id": trace_id, "cache_hit": False, "query": req.query})
        return payload

    return app, traces


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    app, traces = create_app()
    client = TestClient(app)

    h = client.get("/health")
    q = {"query": "rag-agent search-svc 장애 원인", "top_k": 3}
    r1 = client.post("/v1/rag/query", json=q)
    r2 = client.post("/v1/rag/query", json=q)

    result = {
        "health_status": h.status_code,
        "first_status": r1.status_code,
        "second_status": r2.status_code,
        "first_response": r1.json(),
        "second_response": r2.json(),
        "recorded_trace_count": len(traces),
    }
    out_path = save_output_json("ch04_waterfall.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch04_expert", run_expert())
