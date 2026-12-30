"""Expert: AgenticRAGState Conditional Routing (CRAG + Self-RAG + Circuit Breaker)."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from shared.env_config import print_report, seed_everything

LOCAL_KB = [
    ("kb_1", "Giyu guides Tanjiro to meet Urokodaki on Mt. Sagiri."),
    ("kb_2", "Urokodaki trains Tanjiro and teaches WaterBreathing techniques."),
    ("kb_3", "Tanjiro protects Nezuko while searching for a cure."),
]

WEB_FALLBACK_KB = [
    ("web_1", "WaterBreathing has ten core sword forms taught by Sakonji Urokodaki."),
]


class AgenticRAGState(BaseModel):
    query: str
    current_query: str
    documents: list[tuple[str, str]] = Field(default_factory=list)
    relevance_score: float = 0.0
    used_web_fallback: bool = False
    draft_answer: str = ""
    support_score: float = 0.0
    utility_score: float = 0.0
    iterations: int = 0
    max_iterations: int = 3
    status: str = "init"
    trace: list[str] = Field(default_factory=list)


_STOPWORDS = {"how", "many", "does", "do", "the", "a", "an", "is", "are", "of", "in", "to", "and"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def node_retrieve(state: AgenticRAGState, use_web: bool = False) -> AgenticRAGState:
    q_tok = _tokens(state.current_query)
    pool = LOCAL_KB + (WEB_FALLBACK_KB if use_web else [])
    scored = sorted(
        ((doc_id, txt, len(q_tok & _tokens(txt))) for doc_id, txt in pool),
        key=lambda x: (-x[2], x[0]),
    )
    state.documents = [(d, t) for d, t, s in scored if s > 0][:2]
    state.used_web_fallback = state.used_web_fallback or use_web
    state.trace.append(f"retrieve(web={use_web}, hits={len(state.documents)})")
    return state


def node_grade_relevance(state: AgenticRAGState) -> AgenticRAGState:
    q_tok = _tokens(state.current_query)
    if not state.documents or not q_tok:
        state.relevance_score = 0.0
    else:
        ctx = set().union(*(_tokens(t) for _, t in state.documents))
        state.relevance_score = round(len(q_tok & ctx) / len(q_tok), 4)
    state.trace.append(f"crag_grade(rel={state.relevance_score})")
    return state


def node_rewrite_query(state: AgenticRAGState) -> AgenticRAGState:
    rewrite_map = {
        "mentor": "Urokodaki",
        "forms": "WaterBreathing forms",
        "hero": "Tanjiro",
    }
    words = state.current_query.split()
    rewritten = " ".join(rewrite_map.get(w.lower().strip("?"), w) for w in words)
    state.current_query = rewritten
    state.trace.append(f"rewrite_query('{rewritten}')")
    return state


def node_generate(state: AgenticRAGState, attempt: int) -> AgenticRAGState:
    if attempt == 1 and not state.used_web_fallback:
        # Deliberately produce an ungrounded draft first to demonstrate Self-RAG reflection
        state.draft_answer = "The technique might involve unverified lightning dragons."
    else:
        joined = " ".join(t for _, t in state.documents)
        cites = " ".join(f"[{d}]" for d, _ in state.documents)
        state.draft_answer = f"{joined} {cites}".strip()
    state.trace.append(f"generate(attempt={attempt})")
    return state


def node_self_rag_reflect(state: AgenticRAGState) -> AgenticRAGState:
    ans_tok = _tokens(state.draft_answer)
    ctx_tok = set().union(*(_tokens(t) for _, t in state.documents)) if state.documents else set()
    q_tok = _tokens(state.current_query)
    state.support_score = round(len(ans_tok & ctx_tok) / max(len(ans_tok), 1), 4)
    state.utility_score = round(len(ans_tok & q_tok) / max(len(q_tok), 1), 4)
    state.trace.append(f"self_rag(support={state.support_score}, utility={state.utility_score})")
    return state


def run_agentic_pipeline(query: str, max_iterations: int = 3) -> AgenticRAGState:
    state = AgenticRAGState(query=query, current_query=query, max_iterations=max_iterations)

    while state.iterations < state.max_iterations:
        state.iterations += 1
        use_web = state.iterations >= 2 and state.relevance_score < 0.5
        node_retrieve(state, use_web=use_web)
        node_grade_relevance(state)

        if state.relevance_score < 0.5:
            node_rewrite_query(state)
            continue

        node_generate(state, attempt=state.iterations)
        node_self_rag_reflect(state)

        if state.support_score >= 0.4 and state.utility_score >= 0.5:
            state.status = "completed"
            state.trace.append("exit(completed)")
            return state

    state.status = "circuit_breaker_triggered"
    state.trace.append("exit(circuit_breaker)")
    return state


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    success_state = run_agentic_pipeline("How many WaterBreathing forms does mentor teach?", max_iterations=3)
    breaker_state = run_agentic_pipeline("Unrelated quantum mars weather forecast?", max_iterations=2)
    return {
        "chapter": "ch03_expert",
        "success_case": success_state.model_dump(),
        "circuit_breaker_case": breaker_state.model_dump(),
    }


if __name__ == "__main__":
    print_report("Ch03 Expert - Agentic CRAG & Self-RAG", run_expert())
