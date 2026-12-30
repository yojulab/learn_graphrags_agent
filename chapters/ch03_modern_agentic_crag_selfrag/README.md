# Ch03. Agentic RAG 상태 그래프: CRAG & Self-RAG 반성 루프

## 1. 단원 학습 목표 & 아키텍처 위치
- 명시적 `AgenticRAGState` 데이터 구조와 조건부 전이 규칙으로 **State-Graph 라우팅**을 구현합니다.
- **Corrective RAG (CRAG)**: 검색 문서의 관련성을 채점하고 부족할 경우 쿼리 재작성(Query Rewrite) 또는 웹 폴백(Web Fallback)으로 분기합니다.
- **Self-RAG 반성 루프**: 생성 답변의 근거 지지(Support) 및 유용성(Utility)을 점검해 미달 시 재생성하며, **최대 반복 횟수(max_iterations) 서킷 브레이커**로 무한 루프를 방지합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart TD
    R[Retrieve] --> G{CRAG Relevance Grade}
    G -->|Insufficient| RW[Query Rewrite / Web Fallback]
    RW --> R
    G -->|Sufficient| GEN[Generate Answer]
    GEN --> SR{Self-RAG Support & Utility}
    SR -->|Fail & iter < max| GEN
    SR -->|Pass or Circuit Break| END[Final Grounded Answer]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: 단순 CRAG 관련성 평가 및 쿼리 재작성 루프 최소 구현
- `02_expert.py`: `AgenticRAGState` 기반 CRAG + Self-RAG + 서킷 브레이커 (`run_expert()`)
- `lab_minimal.ipynb`: 실행 및 전이 트레이스 확인 노트북
- `test_ch03.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh --profile lecture exec app python3 chapters/ch03_modern_agentic_crag_selfrag/02_expert.py
  ./dockers/run.sh --profile lecture exec app pytest chapters/ch03_modern_agentic_crag_selfrag -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_agentic_crag_selfrag/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_agentic_crag_selfrag/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"CRAG에서 웹 폴백이 호출될 때 신뢰할 수 있는 도메인 화이트리스트 필터를 추가해줘."`
  2. `"Self-RAG 서킷 브레이커가 발동했을 때 사용자에게 반환할 안전 메시지를 설계해줘."`
  3. `"trace 로그를 Mermaid 시퀀스 다이어그램으로 자동 변환하는 유틸리티를 만들어줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 관련성 낮은 초기 질의가 CRAG 재작성을 거쳐 관련 문맥을 확보하는가?
- [ ] Self-RAG가 근거 지지 미달 초안을 감지하고 재생성 또는 안전 종료하는가?
- [ ] 어떤 입력에서도 `iterations <= max_iterations` 불변량이 보장되는가?
- [ ] 실무 팁: 에이전틱 루프에는 반드시 **반복 한도 + 비용/시간 예산(Circuit Breaker)**을 함께 두세요.
