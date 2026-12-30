"""Beginner: SQLite In-Memory Multi-JOIN vs RDF Triple Matching."""

from __future__ import annotations

import sqlite3
from typing import Any

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, role TEXT);
        CREATE TABLE relations (src_id INTEGER, rel TEXT, dst_id INTEGER);
        INSERT INTO entities VALUES (1, 'Tanjiro', 'Slayer'), (2, 'Nezuko', 'Demon'), (3, 'Urokodaki', 'Trainer');
        INSERT INTO relations VALUES (1, 'SIBLING_OF', 2), (3, 'TRAINS', 1);
        """
    )
    rows = conn.execute(
        """
        SELECT e1.name, r1.rel, e2.name, r2.rel, e3.name
        FROM relations r1
        JOIN entities e1 ON r1.src_id = e1.id
        JOIN entities e2 ON r1.dst_id = e2.id
        JOIN relations r2 ON r2.src_id = e2.id
        JOIN entities e3 ON r2.dst_id = e3.id
        WHERE e1.name = 'Urokodaki'
        """
    ).fetchall()
    conn.close()

    triples = [
        ("Urokodaki", "TRAINS", "Tanjiro"),
        ("Tanjiro", "SIBLING_OF", "Nezuko"),
    ]
    rdf_hop1 = [o for s, p, o in triples if s == "Urokodaki" and p == "TRAINS"]
    rdf_hop2 = [o for s, p, o in triples if s in rdf_hop1 and p == "SIBLING_OF"]

    return {
        "chapter": "ch01_beginner",
        "sqlite_2hop_rows": [list(r) for r in rows],
        "rdf_2hop_targets": rdf_hop2,
        "results_match": bool(rows) and rows[0][4] in rdf_hop2,
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner - SQLite JOIN vs RDF Triple", run_beginner())
