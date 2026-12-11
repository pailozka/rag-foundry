# rag-foundry Architecture & Contracts

## 1. Immutable Bundle Contract (`bundle_schema.py`)

Offline ingestion writes a self-contained, checksummed snapshot directory:

| File | Contents |
|---|---|
| `manifest.json` | Schema version (`1.0`), `corpus_name`, UTC `created_at`, record counts, SHA-256 checksums for every `.jsonl` file |
| `documents.jsonl` | Latest `DocumentRecord` per `doc_id`: `version_id` (SHA-256 of bytes), `bucket`, `content_date`, `source_mtime`, `indexed_at`, `supersedes` |
| `chunks.jsonl` | Deduplicated `ChunkRecord` entries (`chunk_id` = SHA-256 of chunk text), `heading_path`, `order`, `char_count` |
| `attachments.jsonl` | `AttachmentRecord` entries from spreadsheets: `parquet_path`, dimensions, `columns`, and compact LLM `schema_card` |
| `status.jsonl` | Mutable `StatusRecord` (`is_draft`, `approved_by`, `approved_at`) joined at bundle time without invalidating conversion or embedding caches |

`verify_manifest_checksums(bundle_dir)` validates every file before indexing begins.

## 2. Read-Only Serving Snapshot (`index_store/<corpus>/`)

`build_snapshot_from_bundle()` builds into a staging directory and swaps atomically:
- ChromaDB persistent store (collection `chunks`, sanitized flat metadata: `heading_path` joined with `" > "`, `is_draft`, `is_draft_known`)
- `bm25_index/` (`bm25s` sparse index tokenized via `TextAnalyzer` + `meta.pkl`)
- `attachments.jsonl` copied alongside for tabular tool discovery

## 3. YAML Corpus Schema (`corpora/*.yaml`)

```yaml
corpus:
  name: my_corpus
  language: en # "en" | "cs" | ...
  buckets: [reports, guides]
  metadata_fields: [doc_id, version_id, bucket, heading_path, is_draft, content_date]
  retrieval:
    top_k: 10
    rrf_k: 60
    max_per_doc: 3
    near_dup_threshold: 0.95
    exact_token_boost: 0.05
    exact_token_patterns: []
  verification:
    enabled: true
    hard_token_patterns: ['\b\d+(?:\.\d+)?\b']
  multilingual:
    cross_lingual_translation: false
  prompts:
    synthesis: synthesis_en.md
```

## 4. Custom Cell Classifier Interface

```python
from rag_foundry_ingest.classifiers import register_classifier

def chemical_smiles_classifier(value: str) -> str | None:
    if " " not in value and len(value) >= 15 and any(ch in value for ch in "()=#"):
        return "identifier"
    return None

register_classifier("smiles", chemical_smiles_classifier)
```
