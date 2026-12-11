---
name: rag-foundry
description: >-
  Use this skill when scaffolding a new RAG project from the rag-foundry template,
  configuring a YAML corpus (English, Czech, or bilingual), running the offline
  rag-ingest convert/bundle/index pipeline, adding custom spreadsheet cell
  classifiers, or wiring hybrid retrieval, post-hoc claim verification, and MCP/eval.
---

# rag-foundry Runbook

Follow this workflow when adapting `/home/kara/rag-foundry` for a new domain or operating an existing corpus.

## 1. Bootstrap a New Project

1. Copy or clone `/home/kara/rag-foundry` to the new workspace (excluding `.venv/`, `index_store/`, `.env`).
2. Create a Python 3.11 environment and install editable packages:
   ```bash
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python \
     -e packages/core -e packages/ingest -e ".[dev]"
   ```
   Add `[docling]` (`-e "packages/ingest[docling]"`) for PDF/DOCX parsing, `[rerank]` (`-e "packages/core[rerank]"`) for CrossEncoder reranking, or `[cs]` (`-e "packages/core[cs]"`) for Czech `simplemma` lemmatization.
3. Copy `.env.example` to `.env` and configure independent `LLM_*` and `EMBEDDING_*` OpenAI-compatible endpoints (works with OpenAI, OpenRouter, Ollama, or vLLM).

## 2. Define a Domain Corpus (`corpora/<domain>.yaml`)

Create `corpora/<domain>.yaml` defining:
- `corpus.name` & `corpus.language` (`en`, `cs`, etc.)
- `corpus.buckets` (top-level folder names under `corpus_dir`, e.g. `reports`, `guides`)
- `corpus.retrieval.exact_token_patterns` & `exact_token_boost` for domain codes (`ERR-402`, `0xB4`, SKU IDs)
- `corpus.verification.hard_token_patterns` for numbers, units, and identifiers checked by `verify_and_redact()`
- `corpus.prompts.synthesis` pointing to a package prompt or custom Markdown file

See [Architecture and Contracts](./references/architecture-and-contracts.md) for the full YAML schema and bundle layout.

## 3. Run the Offline Pipeline (`rag-ingest`)

1. Place raw documents (`.md`, `.txt`, `.pdf`, `.docx`, `.doc`, `.xlsx`, `.xls`) inside `<corpus_dir>/<bucket>/`.
2. Optionally maintain a `status.csv` (`doc_path,is_draft,approved_by,approved_at`) to flag unapproved drafts without invalidating content caches.
3. Execute the full pipeline:
   ```bash
   .venv/bin/rag-ingest run \
     --corpus <domain> \
     --corpus-dir <corpus_dir> \
     --status-csv <status.csv>
   ```
   Or run stages individually (`convert`, `bundle`, `index`). Unchanged documents are skipped via `versions.jsonl`, and unchanged chunks reuse vectors from `embedding_cache.sqlite3`.

## 4. Extend Spreadsheet Routing with Custom Cell Classifiers

The generic spreadsheet router sends `numeric`, `identifier`, and `blob` columns to Parquet (queryable via read-only DuckDB `query_sheet`) and extracts `prose` cells with `[sheet!cell]` anchors.

To add domain-specific cell detection (for example, `bio_sequence` or chemical SMILES):
1. Write a `CellClassifier` function `(value: str) -> str | None` returning a category label or `None`.
2. Register it with `rag_foundry_ingest.register_classifier("my_rule", fn)` or pass `--classifier my_rule` to `rag-ingest convert` / `rag-ingest run`.

## 5. Serving (Web UI & MCP)

Install the serving packages alongside `core` (and `ingest` for MCP `query_sheet`):
```bash
uv pip install --python .venv/bin/python -e packages/web -e packages/mcp
```

- **Web UI + SSE API**:
  ```bash
  .venv/bin/rag-web --host 127.0.0.1 --port 8000
  # or: .venv/bin/uvicorn rag_foundry_web.app:app --reload
  ```
  Exposes `/`, `/health`, `/api/corpora`, `/api/search`, `/api/chat`, and `/api/chat/stream`.
- **MCP Server (`search_docs`, `ask_docs`, `list_sheets`, `query_sheet`)**:
  ```bash
  # Local stdio (Claude Desktop / IDE MCP clients)
  .venv/bin/rag-mcp --transport stdio

  # Streamable HTTP (agent gateways / VPS deployments)
  .venv/bin/rag-mcp --transport http --host 127.0.0.1 --port 8001
  ```

## 6. Evaluation (`rag-eval`)

Run retrieval metrics (`Recall@k`, `MRR`) offline or full synthesis + rubric LLM-as-judge:
```bash
.venv/bin/rag-eval run --corpus demo_en --golden-set demo_data/golden_set.jsonl --skip-synthesis
.venv/bin/rag-eval judge --corpus demo_en --golden-set demo_data/golden_set.jsonl
```

## 7. Verification Checklist

Before finishing any change or publishing a derived project:
1. Run lint: `.venv/bin/ruff check packages tests`
2. Run offline tests: `.venv/bin/pytest -v tests`
3. Verify zero credentials or `.env` files are tracked: `git status --short`
