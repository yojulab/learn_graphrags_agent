"""Beginner: Minimal FastAPI GraphRAG Endpoint verified with TestClient."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from shared.env_config import print_report, seed_everything


class SimpleQuery(BaseModel):
    query: str


def build_app() -> FastAPI:
    app = FastAPI(title="GraphRAG Lecture API (Beginner)")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/rag/query")
    def rag_query(req: SimpleQuery) -> dict[str, Any]:
        return {
            "query": req.query,
            "answer": f"Grounded GraphRAG summary for: {req.query} [graph_1]",
            "citations": ["graph_1"],
        }

    return app


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    client = TestClient(build_app())
    h = client.get("/health").json()
    q = client.post("/v1/rag/query", json={"query": "Who trained Tanjiro?"}).json()
    return {"chapter": "ch04_beginner", "health": h, "query_response": q}


if __name__ == "__main__":
    print_report("Ch04 Beginner - FastAPI GraphRAG Endpoint", run_beginner())
