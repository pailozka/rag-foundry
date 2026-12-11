"""Tests for synthesis, citation retry, graceful degradation, and SSE streaming."""

from __future__ import annotations

import json

from conftest import FakeEmbeddingClient, FakeLLMClient, make_timeout_error
from rag_foundry_core.augmentation import synthesize_answer, synthesize_answer_stream
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.parser import METADATA_START
from rag_foundry_core.retrieval import RetrievalHit, RetrievalResult


def _sample_result(is_draft: bool = False) -> RetrievalResult:
    return RetrievalResult(
        query="What is the detector setpoint?",
        hits=[
            RetrievalHit(
                chunk_id="c1",
                text="Nominal detector setpoint is 42.5 °C with 0.15 ms settling latency.",
                metadata={
                    "doc_id": "reports/2026/thermal",
                    "heading_path": "Conclusions",
                    "is_draft": is_draft,
                },
            )
        ],
    )


def test_synthesize_answer_recovers_missing_citations_and_tracks_draft_flag(
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    first_missing_citations = (
        "The nominal detector setpoint is 42.5 °C.\n\n"
        "---RAG_METADATA---\n"
        "CITATIONS: []\n"
        "CONFIDENCE: high\n"
        "CONFIDENCE_REASON: Explicit setpoint in report.\n"
        "GAPS: none\n"
        "---END_METADATA---"
    )
    retry_citations = (
        "---RAG_METADATA---\n"
        "CITATIONS:\n"
        '  - doc_id: "reports/2026/thermal"\n'
        '    claim: "Nominal detector setpoint is 42.5 °C"\n'
        "---END_METADATA---"
    )
    verify_ok = json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "Verified"}]})

    llm = FakeLLMClient([first_missing_citations, retry_citations, verify_ok])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)

    ans = synthesize_answer(
        query="What is the detector setpoint?",
        result=_sample_result(is_draft=True),
        corpus=demo_en_corpus,
        clients=clients,
        settings=test_settings,
    )
    assert ans.degraded is False
    assert ans.draft_sources_used is True
    assert len(ans.citations) == 1
    assert ans.citations[0]["doc_id"] == "reports/2026/thermal"
    assert ans.redacted_claims == 0
    assert len(llm.calls) == 3  # synthesis + citation retry + batched verify


def test_synthesize_degrades_on_empty_response_and_timeout(
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    # Empty reasoning-model response
    llm_empty = FakeLLMClient(["   \n  "])
    clients_empty = ClientRegistry(
        test_settings, llm_client=llm_empty, embedding_client=fake_embedder
    )
    ans_empty = synthesize_answer(
        "setpoint", _sample_result(), demo_en_corpus, clients_empty, test_settings
    )
    assert ans_empty.degraded is True
    assert ans_empty.confidence == "low"
    assert "42.5 °C" in ans_empty.answer

    # Timeout
    llm_timeout = FakeLLMClient([make_timeout_error()])
    clients_timeout = ClientRegistry(
        test_settings, llm_client=llm_timeout, embedding_client=fake_embedder
    )
    ans_timeout = synthesize_answer(
        "setpoint", _sample_result(), demo_en_corpus, clients_timeout, test_settings
    )
    assert ans_timeout.degraded is True
    assert ans_timeout.confidence == "low"
    assert "42.5 °C" in ans_timeout.answer


def test_synthesize_answer_stream_two_phase_without_metadata_leak(
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    streamed_chunks = [
        "The nominal detector ",
        "setpoint is 42.5 °C.",
        "\n\n---RAG_",
        "METADATA---\n",
        'CITATIONS:\n  - doc_id: "reports/2026/thermal"\n    claim: "setpoint 42.5 °C"\n',
        "CONFIDENCE: high\nCONFIDENCE_REASON: Found in report.\nGAPS: none\n---END_METADATA---",
    ]
    verify_ok = json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]})
    llm = FakeLLMClient([streamed_chunks, verify_ok])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)

    events = list(
        synthesize_answer_stream(
            "What is the detector setpoint?",
            _sample_result(),
            demo_en_corpus,
            clients,
            test_settings,
        )
    )
    types = [e["type"] for e in events]
    assert types[0] == "status"
    assert events[0]["phase"] == "synthesizing"
    assert "delta" in types
    assert any(e["type"] == "status" and e.get("phase") == "verifying" for e in events)
    assert types[-1] == "done"

    deltas_joined = "".join(e["text"] for e in events if e["type"] == "delta")
    assert METADATA_START not in deltas_joined
    assert "CITATIONS:" not in deltas_joined
    assert "42.5 °C" in deltas_joined

    done = events[-1]
    assert done["confidence"] == "high"
    assert done["degraded"] is False
    assert len(done["citations"]) == 1
