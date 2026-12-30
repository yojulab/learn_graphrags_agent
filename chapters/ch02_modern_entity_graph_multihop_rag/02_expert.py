"""Expert: LPG Extraction, Entity Resolution, Vector Seed Search & Multi-Hop GraphRAG."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from shared.env_config import get_env_config, print_report, seed_everything

ALIAS_MAP = {
    "kamado tanjiro": "Tanjiro",
    "tanjiro kamado": "Tanjiro",
    "tanjiro": "Tanjiro",
    "nezuko kamado": "Nezuko",
    "nezuko": "Nezuko",
    "sakonji urokodaki": "Urokodaki",
    "urokodaki": "Urokodaki",
    "giyu tomioka": "Giyu",
    "giyu": "Giyu",
    "water breathing": "WaterBreathing",
}


@dataclass
class LPGNode:
    node_id: str
    label: str
    description: str = ""


@dataclass
class LPGEdge:
    src: str
    rel: str
    dst: str


@dataclass
class InMemoryPropertyGraph:
    nodes: dict[str, LPGNode] = field(default_factory=dict)
    edges: list[LPGEdge] = field(default_factory=list)
    _edge_keys: set[tuple[str, str, str]] = field(default_factory=set)

    def merge_node(self, node_id: str, label: str, description: str = "") -> None:
        if node_id not in self.nodes:
            self.nodes[node_id] = LPGNode(node_id, label, description)
        elif description and description not in self.nodes[node_id].description:
            self.nodes[node_id].description = (self.nodes[node_id].description + " " + description).strip()

    def merge_edge(self, src: str, rel: str, dst: str) -> None:
        key = (src, rel, dst)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self.edges.append(LPGEdge(src, rel, dst))

    def expand_subgraph(self, seeds: list[str], max_hops: int = 2) -> list[LPGEdge]:
        adj: dict[str, list[LPGEdge]] = defaultdict(list)
        for e in self.edges:
            adj[e.src].append(e)
            adj[e.dst].append(e)
        visited = set(seeds)
        q: deque[tuple[str, int]] = deque((s, 0) for s in seeds if s in self.nodes)
        collected: list[LPGEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        while q:
            curr, depth = q.popleft()
            if depth >= max_hops:
                continue
            for edge in adj.get(curr, []):
                ek = (edge.src, edge.rel, edge.dst)
                if ek not in seen_edges:
                    seen_edges.add(ek)
                    collected.append(edge)
                neighbor = edge.dst if edge.src == curr else edge.src
                if neighbor not in visited:
                    visited.add(neighbor)
                    q.append((neighbor, depth + 1))
        return collected


def resolve_entity(raw_name: str) -> str:
    key = re.sub(r"\s+", " ", raw_name.strip().lower())
    return ALIAS_MAP.get(key, raw_name.strip().title())


def extract_and_build_graph(texts: list[str]) -> tuple[InMemoryPropertyGraph, int]:
    """Deterministic pattern-based entity/relation extraction with ER deduplication."""
    patterns = [
        (re.compile(r"([A-Za-z ]+?)\s+guides\s+([A-Za-z ]+)\.", re.I), "GUIDES"),
        (re.compile(r"([A-Za-z ]+?)\s+trains\s+([A-Za-z ]+)\.", re.I), "TRAINS"),
        (re.compile(r"([A-Za-z ]+?)\s+protects\s+([A-Za-z ]+)\.", re.I), "PROTECTS"),
        (re.compile(r"([A-Za-z ]+?)\s+teaches\s+([A-Za-z ]+)\.", re.I), "TEACHES"),
    ]
    graph = InMemoryPropertyGraph()
    raw_mentions = 0
    for txt in texts:
        for pat, rel in patterns:
            for s_raw, d_raw in pat.findall(txt):
                raw_mentions += 2
                s = resolve_entity(s_raw)
                d = resolve_entity(d_raw)
                graph.merge_node(s, "Entity", txt)
                graph.merge_node(d, "Entity", txt)
                graph.merge_edge(s, rel, d)
    return graph, raw_mentions


def _bow_embed(text: str, vocab: list[str]) -> np.ndarray:
    toks = set(re.findall(r"[a-z0-9]+", text.lower()))
    vec = np.array([1.0 if w in toks else 0.0 for w in vocab], dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-12 else vec


def vector_seed_search(graph: InMemoryPropertyGraph, query: str, top_k: int = 1) -> list[tuple[str, float]]:
    all_text = " ".join([query] + [f"{n.node_id} {n.description}" for n in graph.nodes.values()])
    vocab = sorted(set(re.findall(r"[a-z0-9]+", all_text.lower())))
    qv = _bow_embed(query, vocab)
    scores: list[tuple[str, float]] = []
    for nid, node in graph.nodes.items():
        nv = _bow_embed(f"{nid} {node.description}", vocab)
        scores.append((nid, round(float(np.dot(qv, nv)), 4)))
    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:top_k]


def generate_cypher_preview(seed: str, hops: int = 2) -> str:
    return f"MATCH p=(n:Entity {{name: '{seed}'}})-[*1..{hops}]-(m:Entity) RETURN p LIMIT 25"


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    cfg = get_env_config()
    texts = [
        "Giyu Tomioka guides Kamado Tanjiro.",
        "Sakonji Urokodaki trains Tanjiro Kamado.",
        "Urokodaki teaches Water Breathing.",
        "Tanjiro protects Nezuko Kamado.",
    ]
    graph, raw_mentions = extract_and_build_graph(texts)
    seeds = vector_seed_search(graph, "Who guides Giyu?", top_k=1)
    seed_ids = [s[0] for s in seeds]
    hop1_edges = graph.expand_subgraph(seed_ids, max_hops=1)
    hop2_edges = graph.expand_subgraph(seed_ids, max_hops=2)
    hop2_nodes = sorted({e.src for e in hop2_edges} | {e.dst for e in hop2_edges})
    dedup_ratio = round(1.0 - (len(graph.nodes) / max(raw_mentions, 1)), 4)

    return {
        "chapter": "ch02_expert",
        "backend_mode": "in_memory_lpg" if cfg["offline_mode"] else "neo4j_or_age_ready",
        "raw_mentions": raw_mentions,
        "resolved_node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "dedup_ratio": dedup_ratio,
        "vector_seeds": seeds,
        "hop1_edge_count": len(hop1_edges),
        "hop2_edge_count": len(hop2_edges),
        "hop2_nodes": hop2_nodes,
        "cypher_preview": generate_cypher_preview(seed_ids[0], hops=2),
    }


if __name__ == "__main__":
    print_report("Ch02 Expert - Entity Resolution & Hybrid GraphRAG", run_expert())
