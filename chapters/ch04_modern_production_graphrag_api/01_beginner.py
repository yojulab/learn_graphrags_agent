"""Beginner demo: Minimal FastAPI /health & /v1/rag/query response shape."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_incidents


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    incidents = load_incidents()
    top = incidents[0]
    return {
        "health": {"status": "ok", "incident_docs": len(incidents)},
        "query_response": {
            "answer": top["summary"],
            "citations": [top["doc_id"], "graph_1"],
        },
    }


if __name__ == "__main__":
    print_report("ch04_beginner", run_beginner())
