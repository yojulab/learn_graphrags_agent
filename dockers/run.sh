#!/bin/bash
# ============================================================
# GraphRAG Agent Docker Compose Runner
# - .env.docker 또는 .env 파일의 COMPOSE_PROFILES 설정을 읽어 컨테이너를 구동합니다.
# 사용법:
#   ./run.sh up -d                        # .env (또는 .env.docker) 기반 실행
#   ./run.sh --profile lecture up -d      # 오프라인 강의 실습 컨테이너(app) 실행
#   ./run.sh exec app pytest -v           # 강의 챕터 테스트 실행
#   ./run.sh down                         # 종료
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. 환경 파일 선택 (.env 우선 유지, 없으면 .env.docker 폴백)
ENV_FILE=""
if [[ " $* " == *"--profile lecture"* ]] && [ -f .env.docker ]; then
  ENV_FILE=".env.docker"
elif [ -f .env ]; then
  ENV_FILE=".env"
elif [ -f .env.docker ]; then
  ENV_FILE=".env.docker"
fi

if [ -n "$ENV_FILE" ]; then
  PROFILES=$(grep -E '^COMPOSE_PROFILES=' "$ENV_FILE" | cut -d '=' -f2- | tr -d '\r' | tr -d '"' | tr -d "'")
  if [ -n "$PROFILES" ] && [ -z "${COMPOSE_PROFILES:-}" ]; then
    export COMPOSE_PROFILES="$PROFILES"
    echo ">>> [Docker] Loaded COMPOSE_PROFILES from ${ENV_FILE}: '${COMPOSE_PROFILES}'"
  fi
fi

# 2. Docker Compose CLI 판별
if docker compose version >/dev/null 2>&1; then
  COMPOSE_CMD="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE_CMD="docker-compose"
else
  echo ">>> [Error] Neither 'docker compose' nor 'docker-compose' command was found." >&2
  exit 1
fi

if [ -n "$ENV_FILE" ]; then
  echo ">>> [Docker] Executing: ${COMPOSE_CMD} --env-file ${ENV_FILE} $@"
  exec ${COMPOSE_CMD} --env-file "$ENV_FILE" "$@"
else
  echo ">>> [Docker] Executing: ${COMPOSE_CMD} $@"
  exec ${COMPOSE_CMD} "$@"
fi
