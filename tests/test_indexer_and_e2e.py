"""Tests for EmbeddingCache reuse and full end-to-end demo pipeline -> HybridRetriever."""

from __future__ import annotations

from pathlib import Path

from conftest import FakeEmbeddingClient
from rag_foundry_core.bundle_schema import ATTACHMENTS_FILE, AttachmentRecord
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig, load_corpus_config
from rag_foundry_core.retrieval import HybridRetriever
from rag_foundry_ingest.bundle import build_bundle
from rag_foundry_ingest.cli import run_convert
from rag_foundry_ingest.embedding_cache import EmbeddingCache
from rag_foundry_ingest.identity import VersionRegistry
from rag_foundry_ingest.indexer import build_snapshot_from_bundle
from rag_foundry_ingest.spreadsheet import query_sheet
from rag_foundry_ingest.status import CsvStatusProvider


def test_embedding_cache_reuses_unchanged_chunk_vectors(
    tmp_path: Path,
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "reports").mkdir(parents=True)
    doc1 = corpus_dir / "reports" / "stable.md"
    doc2 = corpus_dir / "reports" / "changing.md"
    doc1.write_text(
        "# Stable Report\n\nUnchanged paragraph with forty-plus characters of real text.",
        encoding="utf-8",
    )
    doc2.write_text(
        "# Changing Report\n\nFirst revision paragraph with sufficient character length.",
        encoding="utf-8",
    )

    processed = tmp_path / "processed"
    attachments = tmp_path / "attachments"
    registry_path = tmp_path / "versions.jsonl"
    cache_path = tmp_path / "embed_cache.sqlite3"
    clients = ClientRegistry(test_settings, embedding_client=fake_embedder)

    # Run 1: both chunks are cache misses
    run_convert(corpus_dir, processed, attachments, registry_path, valid_buckets={"reports"})
    bundle1 = tmp_path / "bundle1"
    build_bundle(
        bundle1, "demo_en", VersionRegistry(registry_path), corpus_dir, processed, attachments
    )
    stats1 = build_snapshot_from_bundle(
        bundle1, tmp_path / "snap", demo_en_corpus, clients, test_settings, cache_path=cache_path
    )
    assert stats1.chunks_indexed == 2
    assert stats1.cache_hits == 0
    assert stats1.cache_misses == 2
    assert len(fake_embedder.calls) == 1
    assert EmbeddingCache(cache_path).count(test_settings.embedding_model) == 2

    # Run 2: modify only doc2 -> doc1's chunk must be served from EmbeddingCache
    doc2.write_text(
        "# Changing Report\n\nSecond revision paragraph with brand-new wording and length.",
        encoding="utf-8",
    )
    run_convert(corpus_dir, processed, attachments, registry_path, valid_buckets={"reports"})
    bundle2 = tmp_path / "bundle2"
    build_bundle(
        bundle2, "demo_en", VersionRegistry(registry_path), corpus_dir, processed, attachments
    )
    stats2 = build_snapshot_from_bundle(
        bundle2, tmp_path / "snap", demo_en_corpus, clients, test_settings, cache_path=cache_path
    )
    assert stats2.chunks_indexed == 2
    assert stats2.cache_hits == 1
    assert stats2.cache_misses == 1
    assert len(fake_embedder.calls) == 2
    assert len(fake_embedder.calls[1]) == 1  # only the single changed chunk was embedded


def test_end_to_end_demo_corpus_ingest_to_hybrid_retrieval(
    repo_root: Path,
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    demo_corpus_dir = repo_root / "demo_data" / "corpus"
    status_csv = repo_root / "demo_data" / "status.csv"
    corpus_cfg = load_corpus_config(repo_root / "corpora" / "demo_cs.yaml")

    processed = tmp_path / "processed"
    attachments = tmp_path / "attachments"
    registry_path = tmp_path / "versions.jsonl"
    bundle_dir = tmp_path / "bundle"
    snapshot_dir = tmp_path / "index_store" / "demo"
    cache_path = tmp_path / "embed_cache.sqlite3"

    conv = run_convert(
        corpus_dir=demo_corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        registry_path=registry_path,
        valid_buckets=set(corpus_cfg.buckets),
    )
    assert conv["new"] == 5  # 4 Markdown files + 1 Excel workbook

    status_records = CsvStatusProvider(status_csv, corpus_root=demo_corpus_dir).status_records()
    b_stats = build_bundle(
        out_dir=bundle_dir,
        corpus_name=corpus_cfg.name,
        registry=VersionRegistry(registry_path),
        corpus_root=demo_corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        status_records=status_records,
    )
    assert b_stats.documents == 5
    assert b_stats.attachments == 1
    assert b_stats.missing_markdown == []

    clients = ClientRegistry(test_settings, embedding_client=fake_embedder)
    i_stats = build_snapshot_from_bundle(
        bundle_dir=bundle_dir,
        snapshot_dir=snapshot_dir,
        corpus=corpus_cfg,
        clients=clients,
        settings=test_settings,
        cache_path=cache_path,
    )
    assert i_stats.chunks_indexed > 5

    # Verify XLSX prose rationale is searchable while raw hex blob was excluded from chunks
    retriever = HybridRetriever(snapshot_dir, corpus_cfg, clients, test_settings)
    xlsx_prose_res = retriever.retrieve("preamplifier gain 2.4x low-flux SNR 4300", top_k=3)
    assert xlsx_prose_res.hits
    assert any(
        "helios_s400_calibration_runs_xlsx" in str(h.metadata.get("doc_id"))
        for h in xlsx_prose_res.hits
    )
    assert all("a1b2c3d4e5f60718293a4b5c6d7e8f90" not in h.text for h in xlsx_prose_res.hits)

    # Verify draft status propagation from status.csv
    draft_res = retriever.retrieve("rev C prototype board 2.4x optical gain", top_k=5)
    draft_hits = [
        h
        for h in draft_res.hits
        if h.metadata.get("doc_id") == "reports/2026/helios_s400_draft_calibration_md"
    ]
    assert draft_hits and draft_hits[0].metadata.get("is_draft") is True

    # Verify Czech ASCII query matches diacritics guide
    cs_res = retriever.retrieve("cisteni cocky isopropanolem", top_k=3)
    assert cs_res.hits
    assert cs_res.hits[0].metadata.get("doc_id") == "guides/helios_kalibrace_cs_md"

    # Verify fault code ERR-402 surfaces fault-code documentation
    err_res = retriever.retrieve("ERR-402", top_k=3)
    assert err_res.hits
    assert any("ERR-402" in h.text for h in err_res.hits)

    # Verify Parquet attachment emitted into snapshot is queryable via DuckDB
    att_rows = [
        AttachmentRecord.model_validate_json(line)
        for line in (snapshot_dir / ATTACHMENTS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(att_rows) == 1
    sql_res = query_sheet(
        Path(att_rows[0].parquet_path),
        "SELECT MAX(snr_ratio) AS peak_snr FROM sheet",
    )
    assert sql_res == [{"peak_snr": 4310}]
