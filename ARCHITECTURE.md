# Architecture Decision Records

## ADR-1: Immutable Bundle Handover, Chunk-Hash Cache & Atomic Snapshots

- **Context:** Serving processes must stay read-only and predictable while ingestion handles slow OCR/Docling conversion, mutable approval flags, and partial corpus edits.
- **Decision:** Separate offline `packages/ingest` from read-only runtime `packages/core` via a checksummed bundle (`manifest.json`, `documents.jsonl`, `chunks.jsonl`, `attachments.jsonl`, `status.jsonl`). Track source revisions in an append-only `versions.jsonl` (3 separate clocks: `content_date`, `source_mtime`, `indexed_at`), cache embeddings in SQLite keyed by `(chunk_id, model)`, and build Chroma + `bm25s` snapshots in a staging directory swapped atomically into `index_store/<corpus>/`.
- **Consequence:** Unchanged chunks never trigger re-embedding; approval status changes (`status.csv`) re-bundle without re-converting documents; readers never observe half-written indexes.

## ADR-2: Per-Cell Spreadsheet Routing + Read-Only DuckDB SQL

- **Context:** Scientific and engineering spreadsheets often mix dense numeric tables, long opaque strings (hex blobs, amino-acid/nucleotide sequences), and small amounts of irreplaceable prose rationale. Converting whole sheets to Markdown tables blows up chunk counts and pollutes embeddings; excluding `.xlsx` entirely loses prose rationale.
- **Decision:** `spreadsheet.py` classifies each cell (`numeric`, `identifier`, `blob`, `prose`, `label`) with pluggable `CellClassifier` hooks (`classifiers/bio_sequence.py` shipped as an example). Numeric/identifier/blob columns route to Parquet + compact schema cards (never echoing raw blob/sequence contents into Markdown), while `prose` cells become anchored Markdown notes (`[sheet!cell]`). Guardrails (`MAX_SCAN_ROWS`, `MAX_SCAN_COLS`, `MAX_SHEET_CHARS`) prevent phantom-grid hangs and oversized-sheet blowups. Analytical queries run in-memory via DuckDB after validating `SELECT`/`WITH`-only SQL and setting `SET enable_external_access = false`.

## ADR-3: Shared Multilingual Analyzer & Deterministic Hybrid Retrieval

- **Context:** Index-time and query-time tokenizer mismatches silently break BM25 recall, especially for Czech diacritics and technical fault codes (`ERR-402`, `0xB4`).
- **Decision:** Both `rag-foundry-ingest` and `rag-foundry-core` share `TextAnalyzer`, which preserves hyphenated/hex codes, strips combining diacritics (`NFD` -> drop `Mn` -> `NFC`), and optionally lemmatizes Czech via `simplemma`. `HybridRetriever` merges dense + BM25 rankings with deterministic `RRF` (tie-broken by `chunk_id`), boosts exact technical-code matches, suppresses near-duplicates (`SequenceMatcher >= 0.95`), caps chunks per `doc_id`, and optionally runs lock-serialized `CrossEncoder` reranking.

## ADR-4: Batched Post-Hoc Claim Verification & Graceful Degradation

- **Context:** Prompt instructions alone do not reliably prevent LLMs from pattern-completing plausible numbers or identifiers. At the same time, external LLM endpoints experience timeouts, `429` bursts, and empty reasoning-model responses.
- **Decision:** `verify_and_redact()` locates sentences with configured `hard_token_patterns` using a decimal-safe sentence splitter (`(?<!\d)\.(?!\d)`) and verifies all claim sentences in **one batched JSON entailment call** against their matched source passage, redacting unsupported spans directly. Both synthesis and verification degrade fail-open/gracefully (`degraded=True` returning raw passages, or `verification_unavailable=True` disclosed in `gaps`) so user requests never fail with unhandled 500s.

## ADR-5: Self-Contained Per-Corpus Snapshots & Dual-Transport MCP

- **Context:** Different domains need distinct languages, metadata fields, token patterns, and prompts, while agent integrations require both local IDE (`stdio`) and remote gateway (`streamable-http`) transports.
- **Decision:** Each corpus YAML (`corpora/<name>.yaml`) builds its own isolated snapshot (`index_store/<corpus>/`), while `packages/web` and `packages/mcp` cache `HybridRetriever` instances per corpus name and expose uniform search, verified Q&A, and DuckDB `query_sheet` tools.
