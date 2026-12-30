"""Deterministic offline lecture datasets for learn_graphrags_agent.

Generates and loads:
- data/kg/architecture_incidents.jsonl (12 microservice/DB/incident multi-hop docs)
- data/kg/seed_triples_and_queries.json (seed RDF triples & multi-hop/fallback queries)
- data/README.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
KG_DIR = DATA_DIR / "kg"
OUTPUTS_DIR = DATA_DIR / "outputs"

INCIDENTS_PATH = KG_DIR / "architecture_incidents.jsonl"
SEED_TRIPLES_PATH = KG_DIR / "seed_triples_and_queries.json"
DATA_README_PATH = DATA_DIR / "README.md"


def _build_incidents() -> list[dict[str, Any]]:
    return [
        {"doc_id": "inc-01", "service": "api-gateway", "depends_on": "auth-svc", "incident": "INC-101", "summary": "api-gateway 라우팅 지연이 auth-svc 토큰 검증 병목으로 발생했습니다."},
        {"doc_id": "inc-02", "service": "auth-svc", "depends_on": "redis-session", "incident": "INC-101", "summary": "auth-svc가 redis-session 커넥션 풀 고갈로 504 타임아웃을 반환했습니다."},
        {"doc_id": "inc-03", "service": "order-svc", "depends_on": "postgres-orders", "incident": "INC-102", "summary": "order-svc 주문 생성이 postgres-orders 락 경합으로 지연되었습니다."},
        {"doc_id": "inc-04", "service": "postgres-orders", "depends_on": "storage-nvme", "incident": "INC-102", "summary": "postgres-orders 체크포인트 스파이크가 storage-nvme IOPS 포화를 유발했습니다."},
        {"doc_id": "inc-05", "service": "payment-svc", "depends_on": "pg-gateway", "incident": "INC-103", "summary": "payment-svc 결제 승인이 외부 pg-gateway 응답 지연으로 재시도 폭주를 겪었습니다."},
        {"doc_id": "inc-06", "service": "billing-svc", "depends_on": "payment-svc", "incident": "INC-103", "summary": "billing-svc 정산 배치가 payment-svc 지연의 연쇄 영향으로 실패했습니다."},
        {"doc_id": "inc-07", "service": "search-svc", "depends_on": "vector-index", "incident": "INC-104", "summary": "search-svc 하이브리드 질의가 vector-index HNSW efSearch 과설정으로 느려졌습니다."},
        {"doc_id": "inc-08", "service": "rag-agent", "depends_on": "search-svc", "incident": "INC-104", "summary": "rag-agent 응답 품질이 search-svc 타임아웃 폴백 때문에 저하되었습니다."},
        {"doc_id": "inc-09", "service": "notify-svc", "depends_on": "kafka-bus", "incident": "INC-105", "summary": "notify-svc 알림 발송 지연이 kafka-bus 컨슈머 리밸런싱으로 발생했습니다."},
        {"doc_id": "inc-10", "service": "incident-bot", "depends_on": "notify-svc", "incident": "INC-105", "summary": "incident-bot 온콜 호출이 notify-svc 큐 적체로 4분 지연되었습니다."},
        {"doc_id": "inc-11", "service": "graph-loader", "depends_on": "neo4j-core", "incident": "INC-106", "summary": "graph-loader 배치 적재가 neo4j-core 힙 부족으로 중단되었습니다."},
        {"doc_id": "inc-12", "service": "rag-agent", "depends_on": "graph-loader", "incident": "INC-106", "summary": "rag-agent 2-hop 컨텍스트가 graph-loader 지연으로 구버전을 참조했습니다."},
    ]


def _build_seed_triples_and_queries() -> dict[str, Any]:
    return {
        "triples": [
            ["api-gateway", "DEPENDS_ON", "auth-svc"],
            ["auth-svc", "DEPENDS_ON", "redis-session"],
            ["order-svc", "DEPENDS_ON", "postgres-orders"],
            ["postgres-orders", "DEPENDS_ON", "storage-nvme"],
            ["billing-svc", "DEPENDS_ON", "payment-svc"],
            ["payment-svc", "DEPENDS_ON", "pg-gateway"],
            ["rag-agent", "DEPENDS_ON", "search-svc"],
            ["search-svc", "DEPENDS_ON", "vector-index"],
            ["incident-bot", "DEPENDS_ON", "notify-svc"],
            ["notify-svc", "DEPENDS_ON", "kafka-bus"],
            ["rag-agent", "DEPENDS_ON", "graph-loader"],
            ["graph-loader", "DEPENDS_ON", "neo4j-core"],
        ],
        "entity_aliases": {
            "API 게이트웨이": "api-gateway",
            "api_gateway": "api-gateway",
            "인증 서비스": "auth-svc",
            "레디스 세션": "redis-session",
            "RAG 에이전트": "rag-agent",
            "검색 서비스": "search-svc",
            "벡터 인덱스": "vector-index",
        },
        "queries": [
            {"id": "q_2hop_gw", "question": "api-gateway가 2-hop으로 의존하는 최종 컴포넌트는?", "seed": "api-gateway", "expected_2hop": ["redis-session"]},
            {"id": "q_2hop_rag", "question": "rag-agent 장애의 2-hop 근본 원인은?", "seed": "rag-agent", "expected_2hop": ["vector-index", "neo4j-core"]},
            {"id": "q_fallback", "question": "최신 외부 CVE 보안 패치 릴리즈 버전은?", "requires_web_fallback": True},
        ],
    }


def _build_data_readme() -> str:
    return """# `data/` — `learn_graphrags_agent` 오프라인 실습 데이터셋

모든 파일은 `python3 -m shared.lecture_data` 로 결정론적으로 생성/검증됩니다 (`seed=42`).

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `kg/architecture_incidents.jsonl` | 마이크로서비스·DB·인시던트 멀티홉 문서 12건 (ch01~ch04) | 추적 |
| `kg/seed_triples_and_queries.json` | 시드 RDF 트리플·엔티티 별칭·멀티홉/폴백 질의 (ch01~ch03) | 추적 |
| `outputs/` | 챕터 실행 산출물 (`ch01_rdb_rdf.json` ~ `ch04_waterfall.json`) | `.gitignore` |
"""


def ensure_all_datasets(force: bool = False) -> dict[str, str]:
    KG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if force or not INCIDENTS_PATH.exists():
        rows = _build_incidents()
        INCIDENTS_PATH.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
    if force or not SEED_TRIPLES_PATH.exists():
        SEED_TRIPLES_PATH.write_text(
            json.dumps(_build_seed_triples_and_queries(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if force or not DATA_README_PATH.exists():
        DATA_README_PATH.write_text(_build_data_readme(), encoding="utf-8")

    return {
        "architecture_incidents": str(INCIDENTS_PATH),
        "seed_triples_and_queries": str(SEED_TRIPLES_PATH),
        "data_readme": str(DATA_README_PATH),
    }


def load_incidents() -> list[dict[str, Any]]:
    ensure_all_datasets()
    lines = [ln.strip() for ln in INCIDENTS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def load_seed_triples_and_queries() -> dict[str, Any]:
    ensure_all_datasets()
    return json.loads(SEED_TRIPLES_PATH.read_text(encoding="utf-8"))


def save_output_json(filename: str, payload: dict[str, Any]) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS_DIR / filename
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    paths = ensure_all_datasets(force=True)
    print(json.dumps({"repo": "learn_graphrags_agent", "generated": paths}, ensure_ascii=False, indent=2))
