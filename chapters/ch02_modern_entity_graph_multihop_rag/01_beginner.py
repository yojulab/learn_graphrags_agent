"""Beginner: Minimal In-Memory LPG Graph & 2-Hop BFS Expansion."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from shared.env_config import print_report, seed_everything


def expand_hops(edges: list[tuple[str, str, str]], seed: str, max_hops: int = 2) -> list[tuple[str, str, str]]:
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for s, r, d in edges:
        adj[s].append((r, d))
    visited = {seed}
    queue = deque([(seed, 0)])
    subgraph: list[tuple[str, str, str]] = []
    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for rel, nxt in adj.get(node, []):
            subgraph.append((node, rel, nxt))
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))
    return subgraph


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    edges = [
        ("Giyu", "GUIDES", "Tanjiro"),
        ("Tanjiro", "TRAINED_BY", "Urokodaki"),
        ("Tanjiro", "SIBLING_OF", "Nezuko"),
        ("Urokodaki", "TEACHES", "WaterBreathing"),
    ]
    sub = expand_hops(edges, seed="Giyu", max_hops=2)
    return {
        "chapter": "ch02_beginner",
        "seed": "Giyu",
        "expanded_edges": sub,
        "reached_nodes": sorted({d for _, _, d in sub} | {"Giyu"}),
    }


if __name__ == "__main__":
    print_report("Ch02 Beginner - LPG 2-Hop Expansion", run_beginner())
