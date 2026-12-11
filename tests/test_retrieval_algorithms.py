"""Tests for RRF, exact-token boost, near-dup suppression, per-doc cap, and HybridRetriever."""

from __future__ import annotations

from pathlib import Path

from conftest import FakeEmbeddingClient, build_temp_snapshot
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.retrieval import (
    HybridRetriever,
    RetrievalHit,
    RetrievalResult,
    apply_exact_token_boost,
    apply_per_doc_cap,
    format_results,
    rrf_fuse,
    suppress_near_duplicates,
)


def test_rrf_fuse_is_deterministic_on_score_ties() -> None:
    fused_a = rrf_fuse([["c2", "c1"], ["c1", "c2"]], k=60)
    fused_b = rrf_fuse([["c1", "c2"], ["c2", "c1"]], k=60)
    # Both chunks have identical RRF score; tie-breaker orders by chunk_id ascending.
    assert [cid for cid, _ in fused_a] == ["c1", "c2"]
    assert fused_a == fused_b


def test_exact_token_boost_promotes_fault_code_match() -> None:
    scored = [("c1", 0.02), ("c2", 0.015)]
    texts = {
        "c1": "General spectrometer overview and baseline notes.",
        "c2": "When ADC overflows, error ERR-402 is emitted in burst mode.",
    }
    boosted = apply_exact_token_boost(
        scored=scored,
        texts=texts,
        query="How do I fix ERR-402?",
        patterns=[r"\b(?:ERR|FAULT)-[0-9A-F]{3,6}\b"],
        boost=0.05,
    )
    assert boosted[0][0] == "c2"


def test_suppress_near_duplicates_and_per_doc_cap() -> None:
    texts = {
        "c1": "Nominal detector temperature setpoint is 42.5 C during operation.",
        "c2": "Nominal detector temperature setpoint is 42.5 C during operation!",  # near-dup
        "c3": "Second section of doc A describing optical slit alignment.",
        "c4": "Third section of doc A describing dark current measurements.",
        "c5": "Fourth section of doc A describing calibration intervals.",
        "c6": "Distinct guide B explaining warning 0xB4 and cooling fan inspection.",
    }
    deduped = suppress_near_duplicates(["c1", "c2", "c3", "c4", "c5", "c6"], texts, threshold=0.95)
    assert "c2" not in deduped

    metas = {
        "c1": {"doc_id": "doc_a"},
        "c3": {"doc_id": "doc_a"},
        "c4": {"doc_id": "doc_a"},
        "c5": {"doc_id": "doc_a"},
        "c6": {"doc_id": "doc_b"},
    }
    capped = apply_per_doc_cap(deduped, metas, max_per_doc=2)
    assert capped == ["c1", "c3", "c6"]


def test_format_results_includes_draft_badge_only_for_drafts() -> None:
    result = RetrievalResult(
        query="gain",
        hits=[
            RetrievalHit(
                chunk_id="c1",
                text="Approved thermal text",
                metadata={
                    "doc_id": "reports/approved",
                    "heading_path": "Summary",
                    "is_draft": False,
                },
            ),
            RetrievalHit(
                chunk_id="c2",
                text="Draft gain text",
                metadata={"doc_id": "reports/draft", "heading_path": "Gain", "is_draft": True},
            ),
        ],
    )
    formatted = format_results(result)
    assert "[reports/approved | Summary]" in formatted
    assert "[reports/approved | Summary | DRAFT]" not in formatted
    assert "[reports/draft | Gain | DRAFT]" in formatted


def test_hybrid_retriever_end_to_end_with_filters_and_czech(
    tmp_path: Path,
    demo_cs_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    chunks = [
        {
            "chunk_id": "chk_thermal",
            "text": "Aktivní Peltierův modul udržuje detektor na provozní teplotě 42.5 °C.",
            "metadata": {
                "doc_id": "reports/2026/thermal_md",
                "bucket": "reports",
                "heading_path": "Teplota",
                "is_draft": False,
            },
        },
        {
            "chunk_id": "chk_optics",
            "text": "Pravidelné čištění čočky provádějte bezchlupovým tamponem s isopropanolem.",
            "metadata": {
                "doc_id": "guides/kalibrace_cs_md",
                "bucket": "guides",
                "heading_path": "Čištění optiky",
                "is_draft": False,
            },
        },
        {
            "chunk_id": "chk_err_draft",
            "text": "Předběžná poznámka: chyba ERR-402 nastává při přetečení ADC převodníku.",
            "metadata": {
                "doc_id": "reports/2026/draft_md",
                "bucket": "reports",
                "heading_path": "Chyby",
                "is_draft": True,
            },
        },
    ]
    snap_dir = build_temp_snapshot(tmp_path / "snap_cs", chunks, demo_cs_corpus, fake_embedder)
    clients = ClientRegistry(settings=test_settings, embedding_client=fake_embedder)
    retriever = HybridRetriever(snap_dir, demo_cs_corpus, clients, test_settings)

    # ASCII Czech query matches diacritic Czech passage via shared TextAnalyzer
    res = retriever.retrieve("cisteni cocky isopropanolem", top_k=2)
    assert res.hits
    assert res.hits[0].chunk_id == "chk_optics"

    # Bucket filter restricts hits to reports only
    reports_res = retriever.retrieve("ERR-402", top_k=5, buckets=["reports"])
    assert all(h.metadata.get("bucket") == "reports" for h in reports_res.hits)
    assert reports_res.hits[0].chunk_id == "chk_err_draft"

    # Health check reports live collection & BM25 readiness
    health = retriever.health()
    assert health["chroma_ready"] is True
    assert health["bm25_ready"] is True
    assert health["chunk_count"] == 3
