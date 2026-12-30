"""Expert demo: AgenticRAGState CRAG + Self-RAG reflection loop with circuit breaker."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_incidents, load_seed_triples_and_queries, save_output_json


@dataclass
class AgenticRAGState:
    query: str
    max_iterations: int = 3
    iterations: int = 0
    relevance_score: float = 0.0
    used_web_fallback: bool = False
    supported: bool = False
    status: str = "running"
    trace: list[str] = field(default_factory=list)


def run_agentic_loop(query: str, incidents: list[dict[str, Any]], *, force_low_score: bool = False) -> dict[str, Any]:
    state = AgenticRAGState(query=query, max_iterations=3)
    corpus_text = " ".join(d["service"] + " " + d["summary"] for d in incidents).lower()
    q_toks = [t for t in query.lower().split() if len(t) > 1]

    while state.iterations < state.max_iterations:
        state.iterations += 1
        if force_low_score:
            state.relevance_score = 0.25
        else:
            hits = sum(1 for t in q_toks if t in corpus_text)
            state.relevance_score = round(min(1.0, hits / max(len(q_toks), 1)), 4)

        if state.relevance_score >= 0.7:
            state.supported = True
            state.status = "completed"
            state.trace.append(f"iter{state.iterations}:self_rag_accept(score={state.relevance_score})")
            break

        if not state.used_web_fallback and state.iterations == 1:
            state.used_web_fallback = True
            state.trace.append(f"iter{state.iterations}:crag_rewrite_and_web_fallback(score={state.relevance_score})")
            if not force_low_score:
                # Simulated enriched context raises score on next reflection pass
                q_toks = ["rag-agent"]
        else:
            state.trace.append(f"iter{state.iterations}:self_rag_retry(score={state.relevance_score})")

    if state.status != "completed":
        state.status = "circuit_breaker_triggered"
        state.trace.append("circuit_breaker:max_iterations_reached")

    return {
        "query": state.query,
        "status": state.status,
        "iterations": state.iterations,
        "max_iterations": state.max_iterations,
        "used_web_fallback": state.used_web_fallback,
        "supported": state.supported,
        "trace": state.trace,
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    incidents = load_incidents()
    queries = load_seed_triples_and_queries()["queries"]

    with measure_latency("ch03_agentic_rag") as timer:
        success_case = run_agentic_loop(queries[2]["question"], incidents, force_low_score=False)
        breaker_case = run_agentic_loop("존재하지 않는 미확인 외부 토픽", incidents, force_low_score=True)

    result = {
        "success_case": success_case,
        "circuit_breaker_case": breaker_case,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch03_agentic_rag.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch03_expert", run_expert())
