"""Offline tests for golden-set metrics, rubric LLM-as-judge, and optional RAGAS guard."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from conftest import FakeEmbeddingClient, FakeLLMClient
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import load_corpus_config
from rag_foundry_core.retrieval import HybridRetriever
from rag_foundry_eval.dataset import load_golden_set
from rag_foundry_eval.judge import grade_answer, judge_records
from rag_foundry_eval.ragas_eval import run_ragas
from rag_foundry_eval.runner import EvalRecord, compute_recall_and_mrr, run_eval
from rag_foundry_ingest.bundle import build_bundle
from rag_foundry_ingest.cli import run_convert
from rag_foundry_ingest.identity import VersionRegistry
from rag_foundry_ingest.indexer import build_snapshot_from_bundle
from rag_foundry_ingest.status import CsvStatusProvider


def test_load_demo_golden_set(repo_root: Path) -> None:
    items = load_golden_set(repo_root / "demo_data" / "golden_set.jsonl")
    assert len(items) == 8
    abstain_items = [i for i in items if i.must_abstain]
    assert len(abstain_items) == 2
    assert any(i.language == "cs" for i in items)


def test_compute_recall_and_mrr() -> None:
    hit, rr = compute_recall_and_mrr(["doc_b"], ["doc_a", "doc_a", "doc_b"])
    assert hit is True
    assert rr == 0.5  # deduplicated rank 2 -> 1/2

    miss, zero_rr = compute_recall_and_mrr(["doc_z"], ["doc_a", "doc_b"])
    assert miss is False
    assert zero_rr == 0.0


def test_run_eval_retrieval_only_and_synthesis_metrics(
    repo_root: Path,
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    corpus_dir = repo_root / "demo_data" / "corpus"
    status_csv = repo_root / "demo_data" / "status.csv"
    corpus_cfg = load_corpus_config(repo_root / "corpora" / "demo_cs.yaml")

    processed = tmp_path / "processed"
    attachments = tmp_path / "attachments"
    registry_path = tmp_path / "versions.jsonl"
    bundle_dir = tmp_path / "bundle"
    snapshot_dir = settings_snap = test_settings.corpus_snapshot_dir(corpus_cfg.name)

    run_convert(
        corpus_dir=corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        registry_path=registry_path,
        valid_buckets=set(corpus_cfg.buckets),
    )
    status_rows = CsvStatusProvider(status_csv, corpus_root=corpus_dir).status_records()
    build_bundle(
        out_dir=bundle_dir,
        corpus_name=corpus_cfg.name,
        registry=VersionRegistry(registry_path),
        corpus_root=corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        status_records=status_rows,
    )
    embed_clients = ClientRegistry(test_settings, embedding_client=fake_embedder)
    build_snapshot_from_bundle(
        bundle_dir=bundle_dir,
        snapshot_dir=snapshot_dir,
        corpus=corpus_cfg,
        clients=embed_clients,
        settings=test_settings,
        cache_path=tmp_path / "embed_cache.sqlite3",
    )

    items = load_golden_set(repo_root / "demo_data" / "golden_set.jsonl")
    retriever = HybridRetriever(settings_snap, corpus_cfg, embed_clients, test_settings)

    records, summary = run_eval(
        items=items,
        retriever=retriever,
        corpus=corpus_cfg,
        clients=embed_clients,
        settings=test_settings,
        top_k=5,
        skip_synthesis=True,
    )
    assert len(records) == 8
    assert summary.answerable_queries == 6
    assert summary.abstention_queries == 2
    assert summary.recall_at_k > 0.5
    assert summary.mrr > 0.5

    # Full synthesis run on 1 answerable + 1 unanswerable item
    subset = [items[0], items[6]]
    ans_ok = (
        "The detector setpoint is 42.5 °C.\n\n"
        "---RAG_METADATA---\n"
        'CITATIONS:\n  - doc_id: "reports/2026/helios_s400_thermal_report_md"\n'
        '    claim: "setpoint 42.5 °C"\n'
        "CONFIDENCE: high\nCONFIDENCE_REASON: Found.\nGAPS: none\n---END_METADATA---"
    )
    verify_ok = json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]})
    ans_abstain = (
        "The provided passages do not contain enough information about retail pricing.\n\n"
        "---RAG_METADATA---\nCITATIONS: []\nCONFIDENCE: low\n"
        "CONFIDENCE_REASON: Missing.\nGAPS: pricing\n---END_METADATA---"
    )
    llm = FakeLLMClient([ans_ok, verify_ok, ans_abstain])
    synth_clients = ClientRegistry(
        test_settings, llm_client=llm, embedding_client=fake_embedder
    )
    synth_records, synth_summary = run_eval(
        items=subset,
        retriever=HybridRetriever(settings_snap, corpus_cfg, synth_clients, test_settings),
        corpus=corpus_cfg,
        clients=synth_clients,
        settings=test_settings,
        top_k=3,
        skip_synthesis=False,
    )
    assert len(synth_records) == 2
    assert synth_summary.abstention_rate == 1.0
    assert synth_summary.degraded_rate == 0.0


def test_rubric_judge_pass_retry_and_fail_closed(
    test_settings: Settings, fake_embedder: FakeEmbeddingClient
) -> None:
    pass_json = json.dumps(
        {
            "correctness": "pass",
            "completeness": "pass",
            "no_hallucination": "pass",
            "reasoning": "Matches 42.5 C setpoint.",
        }
    )
    # 1) Valid JSON
    # 2) Empty first response then retry pass
    # 3) Unparseable output -> fails closed across all criteria
    llm = FakeLLMClient([pass_json, "   ", pass_json, "not valid json"])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)

    v1 = grade_answer("q", "ref", "cand", clients, test_settings)
    assert v1["overall"] == "pass"

    v2 = grade_answer("q", "ref", "cand", clients, test_settings)
    assert v2["overall"] == "pass"

    v3 = grade_answer("q", "ref", "cand", clients, test_settings)
    assert v3["overall"] == "fail"
    assert v3["correctness"] == "fail"
    assert v3["completeness"] == "fail"
    assert v3["no_hallucination"] == "fail"

    records = [
        EvalRecord(id="1", query="q1", reference="r1", answer="a1", must_abstain=False),
        EvalRecord(id="2", query="q2", reference="", answer="a2", must_abstain=True),
    ]
    llm2 = FakeLLMClient([pass_json])
    clients2 = ClientRegistry(test_settings, llm_client=llm2, embedding_client=fake_embedder)
    verdicts = judge_records(records, clients2, test_settings)
    assert len(verdicts) == 1
    assert verdicts[0]["id"] == "1"


def test_run_ragas_raises_helpful_error_when_extra_missing(
    test_settings: Settings,
) -> None:
    if importlib.util.find_spec("ragas") is not None:
        pytest.skip("ragas is installed in this environment")
    with pytest.raises(RuntimeError, match="rag-foundry-eval\\[ragas\\]"):
        run_ragas([EvalRecord(id="1", query="q", answer="a")], test_settings)
