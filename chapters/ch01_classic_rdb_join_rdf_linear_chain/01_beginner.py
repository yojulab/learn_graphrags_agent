"""Beginner demo: SQLite 2-hop JOIN vs RDF triple pattern match."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_seed_triples_and_queries


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    seed = load_seed_triples_and_queries()
    triples = [tuple(t) for t in seed["triples"]]

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE edges (src TEXT, rel TEXT, dst TEXT)")
    conn.executemany("INSERT INTO edges VALUES (?, ?, ?)", triples)
    sql_rows = conn.execute(
        "SELECT e2.dst FROM edges e1 JOIN edges e2 ON e1.dst = e2.src WHERE e1.src = 'api-gateway'"
    ).fetchall()
    sql_targets = sorted({r[0] for r in sql_rows})
    conn.close()

    hop1 = {o for s, _, o in triples if s == "api-gateway"}
    rdf_targets = sorted({o for s, _, o in triples if s in hop1})

    return {
        "triple_count": len(triples),
        "sql_2hop_targets": sql_targets,
        "rdf_2hop_targets": rdf_targets,
        "results_match": sql_targets == rdf_targets,
    }


if __name__ == "__main__":
    print_report("ch01_beginner", run_beginner())
