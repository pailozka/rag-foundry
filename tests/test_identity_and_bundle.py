"""Tests for content-addressed identity, version registry, status CSV, and bundle assembly."""

from __future__ import annotations

from pathlib import Path

from rag_foundry_core.bundle_schema import (
    CHUNKS_FILE,
    ChunkRecord,
    verify_manifest_checksums,
)
from rag_foundry_ingest.bundle import build_bundle
from rag_foundry_ingest.converter import convert_document
from rag_foundry_ingest.identity import VersionRegistry, identify, make_doc_id
from rag_foundry_ingest.status import CsvStatusProvider


def test_make_doc_id_preserves_format_suffix_for_dual_renditions(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "reports" / "2026").mkdir(parents=True)
    pdf_path = corpus_dir / "reports" / "2026" / "summary.pdf"
    docx_path = corpus_dir / "reports" / "2026" / "summary.docx"
    pdf_path.write_bytes(b"pdf")
    docx_path.write_bytes(b"docx")

    assert make_doc_id(pdf_path, corpus_dir) == "reports/2026/summary_pdf"
    assert make_doc_id(docx_path, corpus_dir) == "reports/2026/summary_docx"


def test_version_registry_tracks_new_unchanged_and_superseded(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "reports").mkdir(parents=True)
    doc_path = corpus_dir / "reports" / "note.md"
    doc_path.write_text("Version 1 text for note.", encoding="utf-8")

    registry = VersionRegistry(tmp_path / "versions.jsonl")
    id1 = identify(doc_path, corpus_dir, valid_buckets={"reports"})
    assert registry.is_stale(id1) is True
    _, status1 = registry.record(id1)
    assert status1 == "new"

    # Re-identifying unchanged content is a no-op
    id1_again = identify(doc_path, corpus_dir, valid_buckets={"reports"})
    assert registry.is_stale(id1_again) is False
    _, status_same = registry.record(id1_again)
    assert status_same == "unchanged"

    # Modifying bytes creates a superseding version while keeping append-only history
    doc_path.write_text("Version 2 updated text for note.", encoding="utf-8")
    id2 = identify(doc_path, corpus_dir, valid_buckets={"reports"})
    assert registry.is_stale(id2) is True
    recorded2, status2 = registry.record(id2)
    assert status2 == "updated"
    assert recorded2.supersedes == id1.version_id

    reloaded = VersionRegistry(tmp_path / "versions.jsonl")
    hist = reloaded.history(id1.doc_id)
    assert len(hist) == 2
    assert hist[0]["version_id"] == id1.version_id
    assert hist[1]["version_id"] == id2.version_id
    assert hist[1]["supersedes"] == id1.version_id


def test_csv_status_provider_and_bundle_dedup(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "reports").mkdir(parents=True)
    (corpus_dir / "guides").mkdir(parents=True)

    shared_body = (
        "# Shared Section\n\n"
        "This exact calibration paragraph is long enough to exceed the minimum chunk size "
        "and appears verbatim in two separate documents."
    )
    doc_a = corpus_dir / "reports" / "a.md"
    doc_b = corpus_dir / "guides" / "b.md"
    doc_a.write_text(shared_body, encoding="utf-8")
    doc_b.write_text(shared_body, encoding="utf-8")

    status_csv = tmp_path / "status.csv"
    status_csv.write_text(
        "doc_path,is_draft,approved_by,approved_at\n"
        "reports/a.md,1,,\n"
        "guides/b.md,0,qa-lead,2026-06-01T10:00:00Z\n",
        encoding="utf-8",
    )

    processed = tmp_path / "processed"
    attachments = tmp_path / "attachments"
    registry = VersionRegistry(tmp_path / "versions.jsonl")
    for p in (doc_a, doc_b):
        ident = identify(p, corpus_dir, valid_buckets={"reports", "guides"})
        convert_document(p, corpus_dir, processed, attachments, ident.doc_id)
        registry.record(ident)

    status_records = CsvStatusProvider(status_csv, corpus_root=corpus_dir).status_records()
    assert len(status_records) == 2

    bundle_dir = tmp_path / "bundle"
    stats = build_bundle(
        out_dir=bundle_dir,
        corpus_name="demo_en",
        registry=registry,
        corpus_root=corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        status_records=status_records,
    )
    assert stats.documents == 2
    assert stats.chunks_total == 2
    assert stats.chunks_unique == 1
    assert stats.chunks_deduplicated == 1

    manifest = verify_manifest_checksums(bundle_dir)
    assert manifest.counts["chunks"] == 1
    chunk_rows = [
        ChunkRecord.model_validate_json(line)
        for line in (bundle_dir / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(chunk_rows) == 1
