"""Beginner: Minimal Corrective RAG (CRAG) Grading & Query Rewrite."""

from __future__ import annotations

from typing import Any

from shared.env_config import print_report, seed_everything


def grade_relevance(query: str, docs: list[str]) -> float:
    q_terms = set(query.lower().split())
    if not docs or not q_terms:
        return 0.0
    best = max(len(q_terms & set(d.lower().split())) / len(q_terms) for d in docs)
    return round(best, 4)


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    docs = [
        "Urokodaki trains Tanjiro in WaterBreathing swordsmanship.",
        "Nezuko protects humans despite being transformed into a demon.",
    ]
    query = "breathing mentor sword"
    score1 = grade_relevance(query, docs)
    rewritten = "Urokodaki trains Tanjiro WaterBreathing"
    score2 = grade_relevance(rewritten, docs)
    action = "rewrite_and_retrieve" if score1 < 0.5 else "generate"
    return {
        "chapter": "ch03_beginner",
        "initial_score": score1,
        "action": action,
        "rewritten_query": rewritten,
        "post_rewrite_score": score2,
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner - CRAG Grade & Rewrite", run_beginner())
