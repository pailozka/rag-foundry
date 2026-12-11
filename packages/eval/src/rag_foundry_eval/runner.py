"""Offline retrieval and synthesis evaluation runner (Recall@k, MRR, abstention, latency)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from rag_foundry_core.augmentation import synthesize_answer
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.retrieval import HybridRetriever

from rag_foundry_eval.dataset import GoldenItem

_ABSTENTION_CUES = (
    "no relevant passages",
    "do not contain enough",
    "does not contain enough",
    "not specified",
    "cannot be determined",
    "insufficient evidence",
    "cannot answer",
    "nemám dostatek",
    "neobsahují dostatek",
    "nelze určit",
    "není uvedeno",
)


@dataclass
class EvalRecord:
    """Per-query evaluation trace and deterministic metrics."""

    id: str
    query: str
    reference: str = ""
    expected_doc_ids: list[str] = field(default_factory=list)
    must_abstain: bool = False
    retrieved_doc_ids: list[str] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    retrieval_time_s: float = 0.0
    synthesis_time_s: float = 0.0
    answer: str = ""
    confidence: str = "medium"
    degraded: bool = False
    draft_sources_used: bool = False
    redacted_claims: int = 0
    hit_at_k: bool | None = None
    reciprocal_rank: float | None = None
    abstained: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalSummary:
    """Aggregate metrics over a golden-set evaluation run."""

    total_queries: int
    answerable_queries: int
    abstention_queries: int
    recall_at_k: float
    mrr: float
    abstention_rate: float
    degraded_rate: float
    mean_retrieval_s: float
    mean_synthesis_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_recall_and_mrr(
    expected_doc_ids: list[str],
    retrieved_doc_ids: list[str],
) -> tuple[bool, float]:
    """Compute binary hit@k and reciprocal rank over unique ranked ``retrieved_doc_ids``."""
    if not expected_doc_ids:
        return False, 0.0

    expected_set = set(expected_doc_ids)
    deduped_ranked = list(dict.fromkeys(retrieved_doc_ids))
    for rank, doc_id in enumerate(deduped_ranked, start=1):
        if doc_id in expected_set:
            return True, 1.0 / rank
    return False, 0.0


def looks_like_abstention(answer: str, confidence: str, retrieved_count: int) -> bool:
    """Detect whether the pipeline abstained due to missing/insufficient evidence."""
    if retrieved_count == 0:
        return True
    low = answer.lower()
    if any(cue in low for cue in _ABSTENTION_CUES):
        return True
    return confidence == "low" and "not found" in low


def summarize_records(records: list[EvalRecord]) -> EvalSummary:
    """Aggregate deterministic retrieval, abstention, degradation, and latency stats."""
    total = len(records)
    answerable = [r for r in records if not r.must_abstain and r.expected_doc_ids]
    abstain_cases = [r for r in records if r.must_abstain]

    recall = (
        sum(1 for r in answerable if r.hit_at_k) / len(answerable)
        if answerable
        else 0.0
    )
    mrr = (
        sum(r.reciprocal_rank or 0.0 for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )
    abstention_rate = (
        sum(1 for r in abstain_cases if r.abstained) / len(abstain_cases)
        if abstain_cases
        else 0.0
    )
    degraded_rate = (sum(1 for r in records if r.degraded) / total) if total else 0.0
    mean_ret = (sum(r.retrieval_time_s for r in records) / total) if total else 0.0
    mean_syn = (sum(r.synthesis_time_s for r in records) / total) if total else 0.0

    return EvalSummary(
        total_queries=total,
        answerable_queries=len(answerable),
        abstention_queries=len(abstain_cases),
        recall_at_k=round(recall, 4),
        mrr=round(mrr, 4),
        abstention_rate=round(abstention_rate, 4),
        degraded_rate=round(degraded_rate, 4),
        mean_retrieval_s=round(mean_ret, 4),
        mean_synthesis_s=round(mean_syn, 4),
    )


def run_eval(
    items: list[GoldenItem],
    retriever: HybridRetriever,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    top_k: int | None = None,
    skip_synthesis: bool = False,
    verify: bool | None = None,
) -> tuple[list[EvalRecord], EvalSummary]:
    """Execute retrieval (and optionally synthesis) across all golden-set items."""
    records: list[EvalRecord] = []

    for item in items:
        t0 = time.perf_counter()
        res = retriever.retrieve(query=item.query, top_k=top_k, buckets=item.buckets)
        ret_s = time.perf_counter() - t0

        retrieved_doc_ids = [str(hit.metadata.get("doc_id") or "") for hit in res.hits]
        contexts = [hit.text for hit in res.hits]

        hit_at_k: bool | None = None
        rr: float | None = None
        if not item.must_abstain and item.expected_doc_ids:
            hit_at_k, rr = compute_recall_and_mrr(item.expected_doc_ids, retrieved_doc_ids)

        answer_text = ""
        confidence = "medium"
        degraded = False
        draft_used = any(hit.metadata.get("is_draft") is True for hit in res.hits)
        redacted_claims = 0
        syn_s = 0.0
        abstained = len(res.hits) == 0

        if not skip_synthesis:
            t1 = time.perf_counter()
            ans = synthesize_answer(
                query=item.query,
                result=res,
                corpus=corpus,
                clients=clients,
                settings=settings,
                verify=verify,
            )
            syn_s = time.perf_counter() - t1
            answer_text = ans.answer
            confidence = ans.confidence
            degraded = ans.degraded
            draft_used = ans.draft_sources_used
            redacted_claims = ans.redacted_claims
            abstained = looks_like_abstention(answer_text, confidence, len(res.hits))

        records.append(
            EvalRecord(
                id=item.id,
                query=item.query,
                reference=item.reference,
                expected_doc_ids=item.expected_doc_ids,
                must_abstain=item.must_abstain,
                retrieved_doc_ids=retrieved_doc_ids,
                contexts=contexts,
                retrieval_time_s=round(ret_s, 4),
                synthesis_time_s=round(syn_s, 4),
                answer=answer_text,
                confidence=confidence,
                degraded=degraded,
                draft_sources_used=draft_used,
                redacted_claims=redacted_claims,
                hit_at_k=hit_at_k,
                reciprocal_rank=rr,
                abstained=abstained,
            )
        )

    return records, summarize_records(records)
