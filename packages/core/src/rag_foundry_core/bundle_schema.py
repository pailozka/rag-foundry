"""Immutable bundle contract shared between offline ingestion and read-only serving."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

BUNDLE_SCHEMA_VERSION = "1.0"

MANIFEST_FILE = "manifest.json"
DOCUMENTS_FILE = "documents.jsonl"
CHUNKS_FILE = "chunks.jsonl"
ATTACHMENTS_FILE = "attachments.jsonl"
STATUS_FILE = "status.jsonl"

BUNDLE_DATA_FILES = (
    DOCUMENTS_FILE,
    CHUNKS_FILE,
    ATTACHMENTS_FILE,
    STATUS_FILE,
)

BM25_SUBDIR = "bm25_index"
BM25_META_FILE = "meta.pkl"
CHROMA_COLLECTION_NAME = "chunks"


class DocumentRecord(BaseModel):
    """One active document version included in a bundle."""

    doc_id: str
    version_id: str
    source_format: str
    bucket: str
    content_date: str | None = None
    source_mtime: str
    indexed_at: str
    supersedes: str | None = None


class ChunkRecord(BaseModel):
    """A single deduplicated text chunk ready for indexing."""

    chunk_id: str
    doc_id: str
    version_id: str
    bucket: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    order: int = 0
    char_count: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class AttachmentRecord(BaseModel):
    """Tabular attachment metadata and LLM schema card produced from spreadsheets."""

    attachment_id: str
    doc_id: str
    sheet_name: str
    parquet_path: str
    n_rows: int
    n_cols: int
    columns: list[dict[str, Any]] = Field(default_factory=list)
    schema_card: str
    oversized: bool = False


class StatusRecord(BaseModel):
    """Mutable review/approval state decoupled from content-addressed caches."""

    doc_id: str
    is_draft: bool | None = None
    approved_by: str | None = None
    approved_at: str | None = None


class BundleManifest(BaseModel):
    """Top-level manifest describing a bundle snapshot and file SHA-256 checksums."""

    schema_version: str = BUNDLE_SCHEMA_VERSION
    corpus_name: str
    created_at: str
    counts: dict[str, int] = Field(default_factory=dict)
    checksums: dict[str, str] = Field(default_factory=dict)


def sha256_file(path: Path) -> str:
    """Compute streamed SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest_checksums(bundle_dir: Path) -> BundleManifest:
    """Load ``manifest.json`` and verify every recorded file exists with matching SHA-256."""
    manifest_path = bundle_dir / MANIFEST_FILE
    if not manifest_path.exists():
        raise ValueError(f"Missing bundle manifest: {manifest_path}")

    manifest = BundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    for filename, expected_sha in manifest.checksums.items():
        file_path = bundle_dir / filename
        if not file_path.exists():
            raise ValueError(f"Bundle missing file listed in manifest: {file_path}")
        actual_sha = sha256_file(file_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
    return manifest
