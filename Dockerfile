FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_INDEX_ROOT=/data/index_store \
    RAG_CORPUS_CONFIG=/app/corpora/demo_en.yaml

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY packages ./packages
COPY corpora ./corpora

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        ./packages/core \
        ./packages/ingest \
        ./packages/web \
        ./packages/mcp \
        ./packages/eval \
    && mkdir -p /data/index_store /data/attachments \
    && chown -R appuser:appuser /app /data

USER appuser

EXPOSE 8000

CMD ["uvicorn", "rag_foundry_web.app:app", "--host", "0.0.0.0", "--port", "8000"]
