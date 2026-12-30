# Ch01. SQLite Multi-JOIN vs RDF 트리플 매칭과 단일 선형 체인 한계

## 1. 단원 학습 목표 & 아키텍처 위치
- 인메모리 SQLite RDB의 **Multi-JOIN** 다중 홉 질의와 **RDF `(Subject, Predicate, Object)` 트리플 패턴 매칭**을 비교합니다.
- 초기 검색이 핵심 문맥을 놓쳤을 때 재시도 없이 종료되는 **단일 선형 RAG 체인 (`Retrieve -> Generate`)**의 실패 메커니즘을 시연합니다.
- 이후 챕터에서 도입할 LPG 하이브리드 GraphRAG와 Agentic 상태 그래프의 필요성을 확인합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    Q[Multi-Hop Question] --> RDB[SQLite 3-Table JOIN]
    Q --> RDF[RDF Triple Pattern Match]
    Q --> LIN[Linear Chain: Retrieve -> Generate]
    LIN --> FAIL[Missing Bridge Context -> Incomplete Answer]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: SQLite 2-hop JOIN 및 RDF 트리플 조회 최소 구현 (`run_beginner()`)
- `02_expert.py`: 2-hop JOIN vs RDF 트리플 비교 + 선형 체인 실패 vs 오라클 문맥 비교 (`run_expert()`)
- `lab_minimal.ipynb`: 실행 및 비교 노트북
- `test_ch01.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh --profile lecture exec app python3 chapters/ch01_classic_rdb_join_rdf_linear_chain/02_expert.py
  ./dockers/run.sh --profile lecture exec app pytest chapters/ch01_classic_rdb_join_rdf_linear_chain -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_rdb_join_rdf_linear_chain/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_rdb_join_rdf_linear_chain/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"SQLite에서 3-hop 이상의 가변 깊이 경로 탐색을 Recursive CTE로 작성해줘."`
  2. `"RDF 트리플에서 역방향 관계(Inverse Predicate) 조회가 필요한 질의 예시를 추가해줘."`
  3. `"선형 체인이 브릿지 문서를 놓쳤을 때 환각 대신 '정보 부족'을 반환하도록 가드레일을 추가해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] SQLite Multi-JOIN과 RDF 2-hop 트리플 매칭이 동일한 최종 엔티티를 반환하는가?
- [ ] 초기 검색이 1개 문서만 가져왔을 때 선형 체인의 근거 커버리지가 하락하는가?
- [ ] 외부 Neo4j/Postgres 데몬 없이 `sqlite3.connect(':memory:')`만으로 완결 실행되는가?
- [ ] 실무 팁: 다중 홉 질의가 잦은 도메인에서는 관계형 JOIN 폭발과 선형 체인 단일 패스 실패를 동시에 경계해야 합니다.
