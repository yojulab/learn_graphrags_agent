"""Tests for Ch02: Entity Resolution and Hybrid Multi-Hop GraphRAG."""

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


def test_ch02_beginner():
    mod = _load("gr_ch02_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert "search-svc" in res["reached_nodes"]
    assert "vector-index" in res["reached_nodes"]
    assert "neo4j-core" in res["reached_nodes"]


def test_ch02_expert():
    mod = _load("gr_ch02_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["resolved_seed"] == "rag-agent"
    assert res["resolved_node_count"] >= 10
    assert res["edge_count"] == 12
    assert res["hop2_edge_count"] > res["hop1_edge_count"]
    assert "MATCH p=" in res["cypher_preview"]
    assert (REPO_ROOT / "data/outputs/ch02_graphrag.json").is_file()
