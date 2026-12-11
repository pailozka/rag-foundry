"""Tests for metadata parsing and batched post-hoc claim verification."""

from __future__ import annotations

import json

from conftest import FakeEmbeddingClient, FakeLLMClient, make_rate_limit_error, make_timeout_error
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.parser import parse_response
from rag_foundry_core.retrieval import RetrievalHit, RetrievalResult
from rag_foundry_core.verify import (
    REDACTED_PLACEHOLDER,
    count_verifiable_claims,
    split_sentences_with_spans,
    verify_and_redact,
)


def test_parse_response_extracts_metadata_and_handles_malformed_yaml() -> None:
    raw = (
        "The detector operates at 42.5 °C.\n\n"
        "---RAG_METADATA---\n"
        "CITATIONS:\n"
        '  - doc_id: "reports/2026/thermal"\n'
        '    claim: "Detector setpoint is 42.5 °C"\n'
        "CONFIDENCE: high\n"
        "CONFIDENCE_REASON: Directly stated in the approved thermal report.\n"
        "GAPS: missing calibration expiry | none\n"
        "NEXT_QUESTION: What is the warm-up time?\n"
        "---END_METADATA---\n"
    )
    parsed = parse_response(raw)
    assert parsed.answer == "The detector operates at 42.5 °C."
    assert len(parsed.citations) == 1
    assert parsed.citations[0]["doc_id"] == "reports/2026/thermal"
    assert parsed.confidence == "high"
    assert parsed.gaps == ["missing calibration expiry"]
    assert parsed.suggested_next_question == "What is the warm-up time?"

    broken = (
        "Answer prose.\n"
        "---RAG_METADATA---\n"
        "CITATIONS: [unclosed: yaml\n"
        "CONFIDENCE: invalid_level\n"
        "---END_METADATA---\n"
    )
    parsed_broken = parse_response(broken)
    assert parsed_broken.answer == "Answer prose."
    assert parsed_broken.citations == []
    assert parsed_broken.confidence == "medium"


def test_split_sentences_preserves_decimals() -> None:
    text = "Setpoint is 42.5 °C. Settling latency is 0.15 ms."
    spans = split_sentences_with_spans(text)
    assert [s for _, _, s in spans] == [
        "Setpoint is 42.5 °C.",
        "Settling latency is 0.15 ms.",
    ]


def test_verify_and_redact_batched_entailment(
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    answer = (
        "The detector operates at 42.5 °C. "
        "The laser diode lasts 99000 hours without replacement."
    )
    assert count_verifiable_claims(answer, demo_en_corpus.verification.hard_token_patterns) == 2

    verdict_json = json.dumps(
        {
            "verdicts": [
                {"index": 0, "supported": True, "reason": "Matches 42.5 °C in report."},
                {"index": 1, "supported": False, "reason": "99000 hours not in passages."},
            ]
        }
    )
    llm = FakeLLMClient([verdict_json])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)
    result = RetrievalResult(
        query="operating specs",
        hits=[
            RetrievalHit(
                chunk_id="c1",
                text="Active Peltier stage maintains the detector at 42.5 °C.",
                metadata={
                    "doc_id": "reports/thermal",
                    "heading_path": "Summary",
                    "is_draft": False,
                },
            )
        ],
    )

    outcome = verify_and_redact(
        answer=answer,
        citations=[{"doc_id": "reports/thermal", "claim": "The detector operates at 42.5 °C."}],
        result=result,
        corpus=demo_en_corpus,
        clients=clients,
        settings=test_settings,
    )
    assert len(llm.calls) == 1  # single batched call
    assert outcome.checked_count == 2
    assert outcome.redacted_count == 1
    assert "42.5 °C." in outcome.answer
    assert "99000 hours" not in outcome.answer
    assert REDACTED_PLACEHOLDER in outcome.answer


def test_verify_retries_once_on_429_and_degrades_fail_open_on_error(
    demo_en_corpus: CorpusConfig,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    answer = "Detector setpoint is 42.5 °C."
    result = RetrievalResult(
        query="setpoint",
        hits=[
            RetrievalHit(
                chunk_id="c1",
                text="Detector setpoint is 42.5 °C.",
                metadata={"doc_id": "reports/thermal", "heading_path": "Summary"},
            )
        ],
    )

    # 1) 429 then success on retry
    sleeps: list[float] = []
    llm_retry_ok = FakeLLMClient(
        [
            make_rate_limit_error(retry_after="3"),
            json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]}),
        ]
    )
    clients_ok = ClientRegistry(
        test_settings, llm_client=llm_retry_ok, embedding_client=fake_embedder
    )
    out_ok = verify_and_redact(
        answer, [], result, demo_en_corpus, clients_ok, test_settings, sleep_fn=sleeps.append
    )
    assert sleeps == [3.0]
    assert out_ok.verification_unavailable is False
    assert out_ok.redacted_count == 0

    # 2) Timeout fails open without raising or redacting
    llm_timeout = FakeLLMClient([make_timeout_error()])
    clients_fail = ClientRegistry(
        test_settings, llm_client=llm_timeout, embedding_client=fake_embedder
    )
    out_fail = verify_and_redact(
        answer, [], result, demo_en_corpus, clients_fail, test_settings, sleep_fn=lambda _: None
    )
    assert out_fail.verification_unavailable is True
    assert out_fail.answer == answer
    assert any("Verification unavailable" in g for g in out_fail.gaps)
