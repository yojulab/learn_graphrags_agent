"""Expert demo: SQLite multi-JOIN vs RDF triple match vs single-shot linear RAG failure."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_incidents, load_seed_triples_and_queries, save_output_json


def _sqlite_2hop(triples: list[tuple[str, str, str]], seed_node: str) -> list[str]:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE edges (src TEXT, rel TEXT, dst TEXT)")
    conn.executemany("INSERT INTO edges VALUES (?, ?, ?)", triples)
    rows = conn.execute(
        """
        SELECT DISTINCT e2.dst
        FROM edges e1
        JOIN edges e2 ON e1.dst = e2.src
        WHERE e1.src = ? AND e1.rel = 'DEPENDS_ON' AND e2.rel = 'DEPENDS_ON'
        """,
        (seed_node,),
    ).fetchall()
    conn.close()
    return sorted(r[0] for r in rows)


def _rdf_2hop(triples: list[tuple[str, str, str]], seed_node: str) -> list[str]:
    hop1 = {o for s, p, o in triples if s == seed_node and p == "DEPENDS_ON"}
    return sorted({o for s, p, o in triples if s in hop1 and p == "DEPENDS_ON"})


def _linear_rag_top1_failure(incidents: list[dict[str, Any]], query: str, expected_targets: list[str]) -> dict[str, Any]:
    """Single-shot top-1 lexical RAG fails to bridge 2-hop root causes."""
    q_terms = set(query.lower().split())
    best = max(
        incidents,
        key=lambda d: len(q_terms & set((d["service"] + " " + d["summary"]).lower().split())),
    )
    hit_targets = [t for t in expected_targets if t in best["summary"]]
    coverage = len(hit_targets) / max(len(expected_targets), 1)
    return {
        "retrieved_doc": best["doc_id"],
        "retrieved_summary": best["summary"],
        "expected_2hop": expected_targets,
        "hit_targets": hit_targets,
        "coverage": round(coverage, 4),
        "answer_complete": coverage == 1.0,
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    incidents = load_incidents()
    seed = load_seed_triples_and_queries()
    triples = [tuple(t) for t in seed["triples"]]

    with measure_latency("ch01_rdb_rdf") as timer:
        rdb_res = _sqlite_2hop(triples, "rag-agent")
        rdf_res = _rdf_2hop(triples, "rag-agent")
        linear_fail = _linear_rag_top1_failure(
            incidents,
            "rag-agent 장애의 2-hop 근본 원인은?",
            ["vector-index", "neo4j-core"],
        )

    result = {
        "incident_doc_count": len(incidents),
        "triple_count": len(triples),
        "sqlite_2hop_rag_agent": rdb_res,
        "rdf_2hop_rag_agent": rdf_res,
        "backends_agree": rdb_res == rdf_res,
        "linear_rag_failure_demo": linear_fail,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch01_rdb_rdf.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch01_expert", run_expert())
