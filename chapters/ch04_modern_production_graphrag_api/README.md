# Ch04 — Production FastAPI GraphRAG API & Latency Waterfall

FastAPI `/health` 및 `/v1/rag/query` 엔드포인트에 캐시, 32-hex `trace_id`, 단계별 지연시간 워터폴을 통합하고 `TestClient` 로 검증합니다.

## 산출물
- `data/outputs/ch04_waterfall.json`
