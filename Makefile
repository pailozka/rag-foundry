.PHONY: install lint test demo-ingest serve-web serve-mcp-stdio serve-mcp-http eval-offline audit-clean docker-build

VENV_PY ?= .venv/bin/python
VENV_BIN ?= .venv/bin

install:
	uv venv --python 3.11 .venv
	uv pip install --python $(VENV_PY) \
		-e packages/core -e packages/ingest -e packages/web -e packages/mcp -e packages/eval -e ".[dev]"

lint:
	$(VENV_BIN)/ruff check packages tests

test:
	$(VENV_BIN)/pytest -v tests

demo-ingest:
	$(VENV_BIN)/rag-ingest run \
		--corpus demo_en \
		--corpus-dir demo_data/corpus \
		--status-csv demo_data/status.csv

serve-web:
	$(VENV_BIN)/uvicorn rag_foundry_web.app:app --reload --host 127.0.0.1 --port 8000

serve-mcp-stdio:
	$(VENV_BIN)/rag-mcp --transport stdio

serve-mcp-http:
	$(VENV_BIN)/rag-mcp --transport http --host 127.0.0.1 --port 8001

eval-offline:
	$(VENV_BIN)/rag-eval run --corpus demo_en --golden-set demo_data/golden_set.jsonl --skip-synthesis

audit-clean:
	! grep -rnEi "(sk-[A-Za-z0-9]{20}|BEGIN (RSA|OPENSSH) PRIVATE KEY)" \
		packages corpora demo_data tests .env.example README.md ARCHITECTURE.md Dockerfile docker-compose.yml Makefile

docker-build:
	docker compose build
