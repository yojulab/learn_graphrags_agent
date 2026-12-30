# Ch02. 엔티티/관계(LPG) 추출, 엔티티 중복 해소와 하이브리드 Multi-Hop GraphRAG

## 1. 단원 학습 목표 & 아키텍처 위치
- 비정형 텍스트에서 **LPG(Labeled Property Graph) 노드/엣지**를 추출하고, 별칭(Alias)을 통합하는 **엔티티 해소(Entity Resolution)** 파이프라인을 구축합니다.
- **벡터 시드 검색(Vector Seed Search)**으로 출발 노드를 찾은 뒤 **1~2 Hop 서브그래프 확장**을 수행하는 하이브리드 GraphRAG를 구현합니다.
- 선택적으로 `NEO4J_URI` / `POSTGRES_HOST` 환경변수를 참조하되, 오프라인 환경에서는 인메모리 Property Graph 엔진으로 완벽히 폴백합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    T[Raw Episode Texts] --> EX[Entity/Relation Extractor]
    EX --> ER[Entity Resolution / Deduplication]
    ER --> LPG[In-Memory LPG Engine<br/>optional Neo4j/AGE Hook]
    Q[User Query] --> VS[Vector Seed Search]
    VS --> EXP[1~2 Hop Subgraph Expansion]
    LPG --> EXP
    EXP --> CTX[Grounded Multi-Hop Context]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: 인메모리 LPG 엣지 저장 & 1~2 hop BFS 확장 최소 구현
- `02_expert.py`: LPG 추출 + 별칭 중복 해소(ER) + 벡터 시드 + 1~2 hop 하이브리드 GraphRAG
- `lab_minimal.ipynb`: 실행 및 서브그래프 확장 확인 노트북
- `test_ch02.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh --profile lecture exec app python3 chapters/ch02_modern_entity_graph_multihop_rag/02_expert.py
  ./dockers/run.sh --profile lecture exec app pytest chapters/ch02_modern_entity_graph_multihop_rag -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_modern_entity_graph_multihop_rag/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_modern_entity_graph_multihop_rag/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"엔티티 해소(ER)에서 코사인 유사도 기반 별칭 병합 임계값을 추가해줘."`
  2. `"Neo4j 백엔드가 활성화된 경우 generate_cypher_preview()의 Cypher를 read-only로 실행하도록 연결해줘."`
  3. `"2-hop 확장 시 허브 노드 폭발을 막기 위한 max_neighbors 제한 로직을 추가해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 중복 별칭(`Kamado Tanjiro`, `Tanjiro K.`)이 단일 정규 노드로 병합되는가?
- [ ] 1-hop에서는 닿지 않던 정답 노드가 2-hop 서브그래프 확장에서 확보되는가?
- [ ] `offline_mode=True`일 때 외부 DB 연결 오류 없이 정상 동작하는가?
- [ ] 실무 팁: GraphRAG의 품질은 LLM 프롬프트보다 **엔티티 정규화(ER) 일관성**에 가장 크게 좌우됩니다.
