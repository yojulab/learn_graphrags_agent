FROM python:3.12-slim

ENV LANG=ko_KR.UTF-8 \
    LANGUAGE=ko_KR:ko \
    LC_ALL=ko_KR.UTF-8 \
    TZ=Asia/Seoul \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/apps/learn_graphrags_agent

RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && apt-get update && apt-get install -y --no-install-recommends \
       git curl gcc g++ libpq-dev locales \
    && sed -i '/ko_KR.UTF-8/s/^# //g' /etc/locale.gen \
    && locale-gen \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip uv

WORKDIR /apps/learn_graphrags_agent
COPY . /apps/learn_graphrags_agent

RUN uv pip install --system --no-cache numpy scipy pydantic python-dotenv httpx fastapi pytest

CMD ["tail", "-f", "/dev/null"]
