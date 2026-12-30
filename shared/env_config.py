"""Environment loading, deterministic seeding, and latency helpers (offline-safe)."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    from dotenv import load_dotenv

    _ROOT = Path(__file__).resolve().parent.parent
    for _candidate in (_ROOT / ".env", _ROOT / "dockers" / ".env.docker"):
        if _candidate.exists():
            load_dotenv(_candidate, override=False)
except Exception:
    pass


def seed_everything(seed: int = 42) -> int:
    """Seed Python stdlib random and NumPy deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    return seed


def is_offline_mode() -> bool:
    """Return True when offline fallback mode is enabled (default True)."""
    val = os.getenv("LECTURE_OFFLINE_FALLBACK", "true").strip().lower()
    return val in {"1", "true", "yes", "on"}


def get_env_config() -> dict[str, Any]:
    """Return optional Neo4j / Apache AGE / LLM / Langfuse configuration."""
    return {
        "offline_mode": is_offline_mode(),
        "seed": int(os.getenv("RANDOM_SEED", "42")),
        "neo4j_uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "neo4j_database": os.getenv("NEO4J_DATABASE", "db-graphrag-agent"),
        "postgres_host": os.getenv("POSTGRES_HOST", "db_postgres"),
        "postgres_port": int(os.getenv("POSTGRES_PORT", "5432")),
        "postgres_db": os.getenv("POSTGRES_DB", "db_graphrag_agent"),
        "llm_model": os.getenv("LLM_MODEL", "sam860/exaone-4.0:1.2b-thinking-Q8_0"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "bge-m3:567m"),
        "langfuse_host": os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
    }


@contextmanager
def measure_latency(label: str, timings: dict[str, float] | None = None) -> Iterator[dict[str, float]]:
    """Measure elapsed wall-clock milliseconds for a code block."""
    box: dict[str, float] = {"ms": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        box["ms"] = round(elapsed_ms, 4)
        if timings is not None:
            timings[label] = box["ms"]


def print_report(title: str, result: dict[str, Any]) -> None:
    """Pretty-print a structured chapter execution report."""
    print(f"\n{'=' * 64}")
    print(f"[{title}]")
    print(f"{'=' * 64}")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
