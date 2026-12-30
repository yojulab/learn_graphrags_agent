"""Tests for Ch04: Production FastAPI GraphRAG Endpoint."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ch04_beginner():
    mod = _load("gr_ch04_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["health"]["status"] == "ok"
    assert "graph_1" in res["query_response"]["citations"]


def test_ch04_expert():
    mod = _load("gr_ch04_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["health_status"] == 200
    assert res["first_status"] == 200
    assert res["second_status"] == 200
    r1, r2 = res["first_response"], res["second_response"]
    assert r1["cache_hit"] is False
    assert r2["cache_hit"] is True
    assert r1["self_rag_supported"] is True
    assert len(r1["trace_id"]) == 32
    assert "graph_expand_ms" in r1["latency_waterfall_ms"]
    assert res["recorded_trace_count"] == 2
    assert (REPO_ROOT / "data/outputs/ch04_waterfall.json").is_file()
