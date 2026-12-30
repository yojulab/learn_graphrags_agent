"""Tests for Ch03: Agentic RAG State Graph (CRAG & Self-RAG)."""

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


def test_ch03_beginner():
    mod = _load("gr_ch03_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["action"] == "rewrite_and_retrieve"
    assert res["post_rewrite_score"] > res["initial_score"]


def test_ch03_expert():
    mod = _load("gr_ch03_exp", "02_expert.py")
    res = mod.run_expert()
    sc = res["success_case"]
    bc = res["circuit_breaker_case"]
    assert sc["status"] == "completed"
    assert sc["used_web_fallback"] is True
    assert sc["iterations"] <= sc["max_iterations"]
    assert bc["status"] == "circuit_breaker_triggered"
    assert bc["iterations"] == bc["max_iterations"]
    assert (REPO_ROOT / "data/outputs/ch03_agentic_rag.json").is_file()
