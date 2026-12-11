"""Immutable versioned bundle assembly with bundle-wide chunk deduplication."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_foundry_core.bundle_schema import (
    ATTACHMENTS_FILE,
    BUNDLE_DATA_FILES,
    CHUNKS_FILE,
    DOCUMENTS_FILE,
    MANIFEST_FILE,
    STATUS_FILE,
    AttachmentRecord,
    BundleManifest,
    ChunkRecord,
    DocumentRecord,
    StatusRecord,
    sha256_file,
)

from rag_foundry_ingest.chunker import chunk_markdown
from rag_foundry_ingest.converter import processed_markdown_path
from rag_foundry_ingest.identity import VersionRegistry
from rag_foundry_ingest.spreadsheet import _safe_slug


@dataclass
class BundleStats:
    """Summary counters produced by ``build_bundle``."""

    documents: int = 0
    chunks_total: int = 0
    chunks_unique: int = 0
    chunks_deduplicated: int = 0
    attachments: int = 0
    missing_markdown: list[str] = field(default_factory=list)


def _write_jsonl(path: Path, models: list[Any]) -> int:
    with open(path, "w", encoding="utf-8") as fh:
        for item in models:
            payload = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(models)


def _load_sidecar_attachments(doc_id: str, attachments_dir: Path) -> list[AttachmentRecord]:
    safe_stem = _safe_slug(doc_id.replace("/", "__"))
    manifest_path = attachments_dir / f"{safe_stem}.manifest.json"
    if not manifest_path.exists():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return [AttachmentRecord.model_validate(item) for item in raw]


def build_bundle(
    out_dir: Path,
    corpus_name: str,
    registry: VersionRegistry,
    corpus_root: Path,
    processed_dir: Path,
    attachments_dir: Path,
    status_records: list[StatusRecord] | None = None,
) -> BundleStats:
    """Assemble an immutable versioned bundle from the latest registry entries."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_root = Path(corpus_root).resolve()
    processed_dir = Path(processed_dir).resolve()
    attachments_dir = Path(attachments_dir).resolve()

    stats = BundleStats()
    docs: list[DocumentRecord] = []
    chunks: list[ChunkRecord] = []
    attachments: list[AttachmentRecord] = []
    seen_chunk_ids: set[str] = set()

    status_by_doc: dict[str, StatusRecord] = {
        rec.doc_id: rec for rec in (status_records or [])
    }

    latest_map = registry.all_latest()
    for doc_id in sorted(latest_map):
        rec = latest_map[doc_id]
        src_path = Path(rec["source_path"])
        md_path = processed_markdown_path(
            src_path, corpus_root=corpus_root, processed_dir=processed_dir
        )
        if not md_path.exists():
            stats.missing_markdown.append(doc_id)
            continue

        docs.append(
            DocumentRecord(
                doc_id=doc_id,
                version_id=rec["version_id"],
                source_format=rec["source_format"],
                bucket=rec["bucket"],
                content_date=rec.get("content_date"),
                source_mtime=rec["source_mtime"],
                indexed_at=rec["indexed_at"],
                supersedes=rec.get("supersedes"),
            )
        )
        stats.documents += 1

        md_text = md_path.read_text(encoding="utf-8")
        for chunk in chunk_markdown(md_text):
            stats.chunks_total += 1
            if chunk.chunk_id in seen_chunk_ids:
                stats.chunks_deduplicated += 1
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            stats.chunks_unique += 1
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=doc_id,
                    version_id=rec["version_id"],
                    bucket=rec["bucket"],
                    text=chunk.text,
                    heading_path=chunk.heading_path,
                    order=chunk.order,
                    char_count=chunk.char_count,
                )
            )

        doc_attachments = _load_sidecar_attachments(doc_id, attachments_dir)
        attachments.extend(doc_attachments)
        stats.attachments += len(doc_attachments)

    resolved_status: list[StatusRecord] = []
    for doc in docs:
        if doc.doc_id in status_by_doc:
            resolved_status.append(status_by_doc[doc.doc_id])
        else:
            resolved_status.append(StatusRecord(doc_id=doc.doc_id, is_draft=None))

    _write_jsonl(out_dir / DOCUMENTS_FILE, docs)
    _write_jsonl(out_dir / CHUNKS_FILE, chunks)
    _write_jsonl(out_dir / ATTACHMENTS_FILE, attachments)
    _write_jsonl(out_dir / STATUS_FILE, resolved_status)

    checksums = {fname: sha256_file(out_dir / fname) for fname in BUNDLE_DATA_FILES}
    manifest = BundleManifest(
        corpus_name=corpus_name,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        counts={
            "documents": len(docs),
            "chunks": len(chunks),
            "attachments": len(attachments),
            "status": len(resolved_status),
        },
        checksums=checksums,
    )
    (out_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats
