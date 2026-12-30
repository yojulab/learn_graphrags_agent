# `data/` — `learn_graphrags_agent` 오프라인 실습 데이터셋

모든 파일은 `python3 -m shared.lecture_data` 로 결정론적으로 생성/검증됩니다 (`seed=42`).

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `kg/architecture_incidents.jsonl` | 마이크로서비스·DB·인시던트 멀티홉 문서 12건 (ch01~ch04) | 추적 |
| `kg/seed_triples_and_queries.json` | 시드 RDF 트리플·엔티티 별칭·멀티홉/폴백 질의 (ch01~ch03) | 추적 |
| `outputs/` | 챕터 실행 산출물 (`ch01_rdb_rdf.json` ~ `ch04_waterfall.json`) | `.gitignore` |
