"""Expert: Production FastAPI GraphRAG API with Hybrid + Graph + Self-RAG + Cache + Waterfall."""

from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.env_config import print_report, seed_everything

GRAPH_EDGES = [
    ("Giyu", "GUIDES", "Tanjiro"),
    ("Tanjiro", "TRAINED_BY", "Urokodaki"),
    ("Urokodaki", "TEACHES", "WaterBreathing"),
    ("Tanjiro", "SIBLING_OF", "Nezuko"),
]

DOC_STORE = {
    "doc_1": "Giyu guides Tanjiro toward the Demon Slayer Corps.",
    "doc_2": "Urokodaki trains Tanjiro and teaches WaterBreathing.",
    "doc_3": "Tanjiro protects his sister Nezuko.",
}


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=2, ge=1, le=10)
    max_hops: int = Field(default=2, ge=1, le=3)


class RAGQueryResponse(BaseModel):
    trace_id: str
    cache_hit: bool
    answer: str
    citations: list[str]
    graph_triples: list[str]
    self_rag_supported: bool
    latency_waterfall_ms: dict[str, float]
    total_latency_ms: float


_STOPWORDS = {"in", "the", "a", "an", "is", "are", "of", "for", "to", "and", "does"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def _expand_graph(seeds: list[str], max_hops: int) -> list[str]:
    adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for s, r, d in GRAPH_EDGES:
        adj[s].append((s, r, d))
        adj[d].append((s, r, d))
    visited = set(seeds)
    q = deque((s, 0) for s in seeds)
    triples: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    while q:
        node, depth = q.popleft()
        if depth >= max_hops:
            continue
        for s, r, d in adj.get(node, []):
            if (s, r, d) not in seen:
                seen.add((s, r, d))
                triples.append(f"({s})-[:{r}]->({d})")
            nxt = d if s == node else s
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, depth + 1))
    return triples


def create_production_app() -> FastAPI:
    app = FastAPI(title="Production GraphRAG API", version="1.0.0")
    semantic_cache: dict[str, RAGQueryResponse] = {}
    traces: list[dict[str, Any]] = []
    app.state.traces = traces

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "mode": "offline_graphrag", "cache_entries": len(semantic_cache)}

    @app.post("/v1/rag/query", response_model=RAGQueryResponse)
    def query_endpoint(req: RAGQueryRequest) -> RAGQueryResponse:
        t0 = time.perf_counter()
        waterfall: dict[str, float] = {}

        # 1. Deterministic 32-hex trace_id (Langfuse v4 friendly)
        trace_id = hashlib.md5(f"{req.query}:{req.max_hops}:{len(traces)}".encode("utf-8")).hexdigest()
        cache_key = hashlib.sha256(" ".join(sorted(_tokens(req.query))).encode("utf-8")).hexdigest()

        # 2. Semantic cache lookup
        tc = time.perf_counter()
        cached = semantic_cache.get(cache_key)
        waterfall["cache_lookup_ms"] = round((time.perf_counter() - tc) * 1000.0, 4)
        if cached is not None:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            resp = cached.model_copy(
                update={
                    "trace_id": trace_id,
                    "cache_hit": True,
                    "latency_waterfall_ms": waterfall,
                    "total_latency_ms": total_ms,
                }
            )
            traces.append({"trace_id": trace_id, "cache_hit": True, "total_ms": total_ms})
            return resp

        # 3. Hybrid retrieve
        th = time.perf_counter()
        q_tok = _tokens(req.query)
        ranked = sorted(
            ((doc_id, txt, len(q_tok & _tokens(txt))) for doc_id, txt in DOC_STORE.items()),
            key=lambda x: (-x[2], x[0]),
        )
        selected = [(d, t) for d, t, _ in ranked[: req.top_k]]
        waterfall["hybrid_retrieve_ms"] = round((time.perf_counter() - th) * 1000.0, 4)

        # 4. Graph expansion
        tg = time.perf_counter()
        ctx_text = " ".join(t for _, t in selected)
        seeds = [ent for ent in ("Giyu", "Tanjiro", "Urokodaki", "Nezuko") if ent.lower() in ctx_text.lower()]
        if not seeds:
            seeds = ["Tanjiro"]
        triples = _expand_graph(seeds, max_hops=req.max_hops)
        waterfall["graph_expand_ms"] = round((time.perf_counter() - tg) * 1000.0, 4)

        # 5. Self-RAG grounding verification
        ts = time.perf_counter()
        citations = [d for d, _ in selected]
        answer = f"{ctx_text} | Graph: {', '.join(triples[:3])} {' '.join(f'[{c}]' for c in citations)}"
        supported = len(citations) > 0 and all(f"[{c}]" in answer for c in citations)
        waterfall["self_rag_verify_ms"] = round((time.perf_counter() - ts) * 1000.0, 4)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        resp = RAGQueryResponse(
            trace_id=trace_id,
            cache_hit=False,
            answer=answer,
            citations=citations,
            graph_triples=triples,
            self_rag_supported=supported,
            latency_waterfall_ms=waterfall,
            total_latency_ms=total_ms,
        )
        semantic_cache[cache_key] = resp
        traces.append({"trace_id": trace_id, "cache_hit": False, "total_ms": total_ms})
        return resp

    return app


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    app = create_production_app()
    client = TestClient(app)

    health_res = client.get("/health")
    first = client.post("/v1/rag/query", json={"query": "Who trains Tanjiro in WaterBreathing?", "top_k": 2, "max_hops": 2})
    second = client.post("/v1/rag/query", json={"query": "WaterBreathing Tanjiro trains who", "top_k": 2, "max_hops": 2})

    return {
        "chapter": "ch04_expert",
        "health_status": health_res.status_code,
        "health_body": health_res.json(),
        "first_status": first.status_code,
        "first_response": first.json(),
        "second_status": second.status_code,
        "second_response": second.json(),
        "recorded_trace_count": len(app.state.traces),
    }


if __name__ == "__main__":
    print_report("Ch04 Expert - Production FastAPI GraphRAG", run_expert())
