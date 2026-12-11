"""Public API exports for rag-foundry-eval."""

from rag_foundry_eval.dataset import GoldenItem, load_golden_set
from rag_foundry_eval.judge import grade_answer, judge_records
from rag_foundry_eval.ragas_eval import run_ragas
from rag_foundry_eval.runner import (
    EvalRecord,
    EvalSummary,
    compute_recall_and_mrr,
    looks_like_abstention,
    run_eval,
    summarize_records,
)

__all__ = [
    "EvalRecord",
    "EvalSummary",
    "GoldenItem",
    "compute_recall_and_mrr",
    "grade_answer",
    "judge_records",
    "load_golden_set",
    "looks_like_abstention",
    "run_eval",
    "run_ragas",
    "summarize_records",
]
