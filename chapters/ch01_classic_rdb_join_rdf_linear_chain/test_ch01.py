"""Tests for Ch01: SQLite Multi-JOIN vs RDF and Linear RAG Failure."""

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


def test_ch01_beginner():
    mod = _load("gr_ch01_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["results_match"] is True
    assert res["rdf_2hop_targets"] == ["redis-session"]


def test_ch01_expert():
    mod = _load("gr_ch01_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["incident_doc_count"] == 12
    assert res["backends_agree"] is True
    assert res["sqlite_2hop_rag_agent"] == ["neo4j-core", "vector-index"]
    assert res["linear_rag_failure_demo"]["answer_complete"] is False
    assert res["linear_rag_failure_demo"]["coverage"] < 1.0
    assert (REPO_ROOT / "data/outputs/ch01_rdb_rdf.json").is_file()
