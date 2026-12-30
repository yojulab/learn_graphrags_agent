"""Expert: Multi-Hop RDB JOIN vs RDF Pattern Matching & Linear RAG Chain Failure Demo."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from shared.env_config import measure_latency, print_report, seed_everything


@dataclass(frozen=True)
class Triple:
    subject: str
    predicate: str
    obj: str


def query_sqlite_multihop(seed_entity: str) -> list[tuple[str, str, str]]:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE node (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE edge (src INTEGER, rel TEXT, dst INTEGER);
        INSERT INTO node VALUES
            (1, 'Tanjiro', 'Human'),
            (2, 'Nezuko', 'Demon'),
            (3, 'Urokodaki', 'Human'),
            (4, 'WaterBreathing', 'Skill'),
            (5, 'Giyu', 'Hashira');
        INSERT INTO edge VALUES
            (5, 'GUIDES', 1),
            (1, 'TRAINED_BY', 3),
            (3, 'TEACHES', 4),
            (1, 'SIBLING_OF', 2);
        """
    )
    rows = conn.execute(
        """
        SELECT n1.name, n2.name, n3.name
        FROM edge e1
        JOIN node n1 ON e1.src = n1.id
        JOIN node n2 ON e1.dst = n2.id
        JOIN edge e2 ON e2.src = n2.id
        JOIN node n3 ON e2.dst = n3.id
        WHERE n1.name = ?
        ORDER BY n2.name, n3.name
        """,
        (seed_entity,),
    ).fetchall()
    conn.close()
    return [(r[0], r[1], r[2]) for r in rows]


def match_rdf_2hop(triples: list[Triple], start_node: str) -> list[tuple[str, str, str]]:
    hop1 = [t for t in triples if t.subject == start_node]
    paths: list[tuple[str, str, str]] = []
    for t1 in hop1:
        for t2 in triples:
            if t2.subject == t1.obj:
                paths.append((t1.subject, t1.obj, t2.obj))
    return sorted(paths)


def linear_rag_chain(query: str, corpus: dict[str, str], required_entities: set[str]) -> dict[str, Any]:
    """Single-shot Retrieve -> Generate chain with no retry or graph expansion."""
    q_words = set(query.lower().split())
    scored = sorted(
        ((doc_id, len(q_words & set(text.lower().split()))) for doc_id, text in corpus.items()),
        key=lambda x: (-x[1], x[0]),
    )
    # Single-shot top-1 retrieval often misses the bridge document
    top1_id = scored[0][0]
    context = corpus[top1_id]
    found = {ent for ent in required_entities if ent.lower() in context.lower()}
    missing = sorted(required_entities - found)
    return {
        "retrieved_doc": top1_id,
        "found_entities": sorted(found),
        "missing_entities": missing,
        "answer_complete": len(missing) == 0,
        "coverage": round(len(found) / max(len(required_entities), 1), 4),
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    triples = [
        Triple("Giyu", "GUIDES", "Tanjiro"),
        Triple("Tanjiro", "TRAINED_BY", "Urokodaki"),
        Triple("Urokodaki", "TEACHES", "WaterBreathing"),
        Triple("Tanjiro", "SIBLING_OF", "Nezuko"),
    ]
    timings: dict[str, float] = {}
    with measure_latency("sqlite_join_ms", timings):
        sqlite_paths = query_sqlite_multihop("Giyu")
    with measure_latency("rdf_match_ms", timings):
        rdf_paths = match_rdf_2hop(triples, "Giyu")

    corpus = {
        "doc_a": "Giyu guides Tanjiro toward the Demon Slayer Corps.",
        "doc_b": "Tanjiro is trained by Urokodaki in the mountains.",
        "doc_c": "Urokodaki teaches WaterBreathing style.",
    }
    query = "Who guides Tanjiro and what style does his mentor teach?"
    required = {"Giyu", "Tanjiro", "Urokodaki", "WaterBreathing"}
    linear_result = linear_rag_chain(query, corpus, required)

    return {
        "chapter": "ch01_expert",
        "sqlite_2hop_paths": sqlite_paths,
        "rdf_2hop_paths": rdf_paths,
        "backends_agree": sqlite_paths == rdf_paths,
        "linear_rag_failure_demo": linear_result,
        "timings_ms": timings,
    }


if __name__ == "__main__":
    print_report("Ch01 Expert - RDB JOIN vs RDF & Linear RAG Failure", run_expert())
