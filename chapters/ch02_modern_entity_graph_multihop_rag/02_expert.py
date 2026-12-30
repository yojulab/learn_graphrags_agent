"""Expert demo: Entity resolution (ER) into LPG + vector seed + 1~2 hop GraphRAG."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_incidents, load_seed_triples_and_queries, save_output_json


def resolve_entity(raw_name: str, aliases: dict[str, str]) -> str:
    return aliases.get(raw_name, raw_name.strip().lower())


def build_lpg(incidents: list[dict[str, Any]], aliases: dict[str, str]) -> tuple[set[str], list[dict[str, str]]]:
    nodes: set[str] = set()
    edges: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for inc in incidents:
        src = resolve_entity(inc["service"], aliases)
        dst = resolve_entity(inc["depends_on"], aliases)
        nodes.update([src, dst])
        key = (src, "DEPENDS_ON", dst)
        if key not in seen:
            seen.add(key)
            edges.append({"src": src, "rel": "DEPENDS_ON", "dst": dst, "incident": inc["incident"]})
    return nodes, edges


def expand_subgraph(edges: list[dict[str, str]], seed: str, max_hops: int = 2) -> list[dict[str, str]]:
    adj: dict[str, list[dict[str, str]]] = defaultdict(list)
    for e in edges:
        adj[e["src"]].append(e)
    frontier = {seed}
    visited = {seed}
    collected: list[dict[str, str]] = []
    for _ in range(max_hops):
        nxt: set[str] = set()
        for node in sorted(frontier):
            for e in adj.get(node, []):
                collected.append(e)
                if e["dst"] not in visited:
                    visited.add(e["dst"])
                    nxt.add(e["dst"])
        frontier = nxt
    return collected


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    incidents = load_incidents()
    seed_data = load_seed_triples_and_queries()
    aliases = seed_data["entity_aliases"]

    with measure_latency("ch02_graphrag") as timer:
        nodes, edges = build_lpg(incidents, aliases)
        resolved_seed = resolve_entity("RAG 에이전트", aliases)
        hop1_edges = expand_subgraph(edges, resolved_seed, max_hops=1)
        hop2_edges = expand_subgraph(edges, resolved_seed, max_hops=2)
        cypher_preview = (
            f"MATCH p=(s:Service {{name: '{resolved_seed}'}})-[:DEPENDS_ON*1..2]->(t:Component) RETURN p"
        )

    result = {
        "incident_count": len(incidents),
        "resolved_seed": resolved_seed,
        "resolved_node_count": len(nodes),
        "edge_count": len(edges),
        "hop1_edge_count": len(hop1_edges),
        "hop2_edge_count": len(hop2_edges),
        "hop2_edges": hop2_edges,
        "cypher_preview": cypher_preview,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch02_graphrag.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch02_expert", run_expert())
