"""Beginner demo: Minimal CRAG relevance check & query rewrite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    initial_score = 0.38
    action = "rewrite_and_retrieve" if initial_score < 0.6 else "generate"
    post_rewrite_score = 0.84 if action == "rewrite_and_retrieve" else initial_score
    return {
        "initial_score": initial_score,
        "action": action,
        "post_rewrite_score": post_rewrite_score,
    }


if __name__ == "__main__":
    print_report("ch03_beginner", run_beginner())
