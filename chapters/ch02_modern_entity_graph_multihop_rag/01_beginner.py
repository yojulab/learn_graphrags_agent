"""Beginner demo: LPG graph 2-hop neighborhood expansion from a seed node."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_seed_triples_and_queries


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    data = load_seed_triples_and_queries()
    adj: dict[str, list[str]] = defaultdict(list)
    for s, _, o in data["triples"]:
        adj[s].append(o)

    seed = "rag-agent"
    hop1 = sorted(adj[seed])
    hop2 = sorted({n for h in hop1 for n in adj[h]})
    return {
        "seed": seed,
        "hop1": hop1,
        "hop2": hop2,
        "reached_nodes": sorted(set(hop1) | set(hop2)),
    }


if __name__ == "__main__":
    print_report("ch02_beginner", run_beginner())
