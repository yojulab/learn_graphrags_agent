# Ch04. 프로덕션 FastAPI GraphRAG API: 캐시, 트레이싱 & 지연시간 워터폴

## 1. 단원 학습 목표 & 아키텍처 위치
- 앞선 **Hybrid Search + GraphRAG + Self-RAG + Semantic Cache + Trace Logging**을 단일 **FastAPI 프로덕션 API**(`/health`, `/v1/rag/query`)로 통합합니다.
- 단계별 지연시간(`cache_lookup_ms`, `hybrid_retrieve_ms`, `graph_expand_ms`, `self_rag_verify_ms`)을 측정하는 **Latency Waterfall**을 응답에 포함합니다.
- `fastapi.testclient.TestClient`로 서버 기동 없이 오프라인 E2E 계약 테스트를 수행합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    C[Client / TestClient] --> API[POST /v1/rag/query]
    API --> CACHE{Semantic Cache}
    CACHE -->|Hit| RESP[Response + Waterfall + trace_id]
    CACHE -->|Miss| HYB[Hybrid Retrieve]
    HYB --> GR[1~2 Hop Graph Expand]
    GR --> SR[Self-RAG Verification]
    SR --> RESP
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: FastAPI `/health` + `/v1/rag/query` 최소 앱 & `TestClient` 실행
- `02_expert.py`: Semantic Cache, GraphRAG, Self-RAG, `trace_id`, 단계별 Latency Waterfall 프로덕션 API
- `lab_minimal.ipynb`: API 호출 및 캐시 미스/히트 비교 노트북
- `test_ch04.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh --profile lecture exec app python3 chapters/ch04_modern_production_graphrag_api/02_expert.py
  ./dockers/run.sh --profile lecture exec app pytest chapters/ch04_modern_production_graphrag_api -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_production_graphrag_api/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_production_graphrag_api/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"응답의 latency_waterfall에 p50/p95 집계용 메트릭 레지스트리(/metrics)를 추가해줘."`
  2. `"Langfuse v4 트레이스 컨텍스트(32-hex trace_id)와 호환되도록 trace_id 생성을 검증해줘."`
  3. `"잘못된 입력(빈 query 또는 top_k>20)에 대한 422 검증 테스트를 추가해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] `GET /health`가 HTTP 200과 `status=ok`를 반환하는가?
- [ ] 동일 질의 2차 요청 시 `cache_hit=True`로 전환되며 워터폴 지연시간이 기록되는가?
- [ ] 모든 응답이 `trace_id`(32-hex)와 근거 인용(`[doc_id]`)을 포함하는가?
- [ ] 실무 팁: 프로덕션 GraphRAG에서는 **단계별 워터폴 로깅**이 병목(임베딩/그래프 순회/LLM 생성) 진단의 출발점입니다.
