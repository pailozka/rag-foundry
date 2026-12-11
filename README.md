# rag-foundry

A modular, domain-agnostic **production RAG monorepo template** built around five decoupled Python packages: offline ingestion with an immutable bundle contract, hybrid retrieval, batched post-hoc claim verification, two-phase SSE streaming UI, dual-transport FastMCP server, and golden-set / rubric LLM-judge evaluation.

## Key Engineering Highlights

- **Immutable Bundle Handover + Chunk-Hash Embedding Cache**: Offline ingestion writes a checksummed snapshot (`manifest.json`, `documents.jsonl`, `chunks.jsonl`, `attachments.jsonl`, `status.jsonl`) from an append-only `VersionRegistry`. Rebuilding after edits skips unchanged documents and reuses cached embeddings in SQLite (`(chunk_id, model)`), then swaps the serving snapshot atomically via staging rename.
- **Generic Per-Cell Spreadsheet Routing**: Instead of dumping wide `.xlsx` tables into giant whitespace-padded Markdown chunks or blocking spreadsheets altogether, `rag-foundry-ingest` profiles each cell (`numeric`, `identifier`, `blob`, `prose`, `label`), stores tabular columns in Parquet (queryable via read-only DuckDB `query_sheet` with `SET enable_external_access = false`), keeps raw blobs out of the vector index, enforces phantom-grid & oversized-sheet gates, and supports pluggable custom cell classifiers (e.g. `bio_sequence`).
- **Deterministic Hybrid Retrieval (`ChromaDB` + `bm25s`)**: Combines dense embeddings and BM25 using a shared multilingual `TextAnalyzer` (Czech NFD diacritics folding + optional `simplemma` lemmatization; technical code preservation like `ERR-402` and `0xB4`), deterministic RRF tie-breaking, exact-token boosting, near-duplicate suppression (`SequenceMatcher`), per-document diversity caps, and optional lock-serialized `CrossEncoder` reranking.
- **Batched Post-Hoc Claim Verification & Graceful Degradation**: Every answer sentence carrying specific numbers, units, or fault codes is verified in a single batched LLM entailment call against matched source passages, redacting unsupported claims by exact character span. Synthesis and verification degrade gracefully (`degraded=True` raw evidence or `verification_unavailable=True`) on timeouts, `429` bursts, or empty reasoning-model responses — never crashing with a 500.
- **Dual-Transport Serving & Evaluation**: Zero-build FastAPI + vanilla HTML/CSS/JS SSE UI (`packages/web`), FastMCP server (`stdio` and `streamable-http` in `packages/mcp`) exposing `search_docs`, `ask_docs`, `list_sheets`, and `query_sheet`, plus offline `Recall@k`/`MRR`, binary pass/fail rubric LLM-as-judge, and optional RAGAS (`packages/eval`).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Offline Pipeline (packages/ingest)"]
        RAW["Raw Docs (.md, .pdf, .docx, .doc, .xlsx, .xls)"] --> ID["Content-Addressed Identity & VersionRegistry"]
        ID --> CONV["Docling / LibreOffice / Native MD"]
        ID --> XLS["Per-Cell Spreadsheet Router"]
        CONV --> BUNDLE["Immutable Bundle + SHA-256 Manifest"]
        XLS --> BUNDLE
        XLS --> PQ["Parquet Sheets"]
        STAT["StatusProvider (CSV)"] --> BUNDLE
        BUNDLE --> IDX["Atomic Indexer (EmbeddingCache + Chroma + bm25s)"]
    end

    subgraph Serve["Read-Only Serving (packages/core, web, mcp)"]
        IDX --> SNAP[("index_store/&lt;corpus&gt;/")]
        SNAP --> RET["HybridRetriever (Dense + BM25 + RRF + Boost + Dedup + Cap)"]
        RET --> SYN["Grounded Synthesis + SSE Stream"]
        SYN --> VER["Batched Claim Verifier"]
        VER --> WEB["FastAPI Web UI (:8000)"]
        VER --> MCP["FastMCP Server (stdio / :8001)"]
        PQ --> MCP
    end
```

## Quickstart

### 1. Install (Python 3.11 via `uv`)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  -e packages/core -e packages/ingest -e packages/web -e packages/mcp -e packages/eval -e ".[dev]"
```

Optional extras:
- PDF/DOCX parsing: `uv pip install --python .venv/bin/python -e "packages/ingest[docling]"`
- CrossEncoder reranking: `uv pip install --python .venv/bin/python -e "packages/core[rerank]"`
- Czech lemmatization: `uv pip install --python .venv/bin/python -e "packages/core[cs]"`
- RAGAS metrics: `uv pip install --python .venv/bin/python -e "packages/eval[ragas]"`

### 2. Run the 100% Offline Test Suite

No API keys, network access, or model downloads required:

```bash
.venv/bin/ruff check packages tests
.venv/bin/pytest -v tests
```

### 3. Configure Providers (`.env`)

Copy `.env.example` to `.env`. LLM and embedding endpoints are configured independently:

| Provider Setup | `LLM_BASE_URL` / `LLM_MODEL` | `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` |
|---|---|---|
| **OpenAI** | `https://api.openai.com/v1` / `gpt-4o-mini` | `https://api.openai.com/v1` / `text-embedding-3-small` |
| **OpenRouter LLM + OpenAI Embeddings** | `https://openrouter.ai/api/v1` / `deepseek/deepseek-chat` | `https://api.openai.com/v1` / `text-embedding-3-small` |
| **Local Ollama** | `http://127.0.0.1:11434/v1` / `qwen2.5:14b` | `http://127.0.0.1:11434/v1` / `nomic-embed-text` |

### 4. Run the Demo Corpus End-to-End

```bash
# 1. Ingest synthetic EN/CS reports, guides, calibration.xlsx, and draft status.csv
.venv/bin/rag-ingest run \
  --corpus demo_en \
  --corpus-dir demo_data/corpus \
  --status-csv demo_data/status.csv

# 2. Start the Web UI + SSE streaming API (http://127.0.0.1:8000)
.venv/bin/rag-web

# 3. Or run the MCP server (stdio for IDEs, or HTTP on :8001)
.venv/bin/rag-mcp --transport stdio
.venv/bin/rag-mcp --transport http --host 127.0.0.1 --port 8001

# 4. Run golden-set retrieval & rubric judge evaluation
.venv/bin/rag-eval run --corpus demo_en --golden-set demo_data/golden_set.jsonl
.venv/bin/rag-eval judge --corpus demo_en --golden-set demo_data/golden_set.jsonl
```

## Reuse for a New Project in 3 Steps

1. Clone/copy this template and add your corpus config at `corpora/<domain>.yaml` (language, buckets, `exact_token_patterns`, `hard_token_patterns`, synthesis prompt).
2. Place documents in `<corpus_dir>/<bucket>/` (optionally add custom cell classifiers via `register_classifier` and a `status.csv` for draft tracking) and run `rag-ingest run`.
3. Launch `rag-web` or `rag-mcp`, or deploy via Docker Compose (`docker compose up --build` for Web, `docker compose --profile mcp up --build` for Web + MCP).

See [ARCHITECTURE.md](./ARCHITECTURE.md) for Architecture Decision Records and [.agents/skills/rag-foundry/SKILL.md](./.agents/skills/rag-foundry/SKILL.md) for the AI agent runbook.
