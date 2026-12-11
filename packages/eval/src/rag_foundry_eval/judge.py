"""Rubric-based binary pass/fail LLM-as-judge evaluation."""

from __future__ import annotations

import json
from typing import Any

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings

from rag_foundry_eval.runner import EvalRecord

RUBRIC_PROMPT = """You are a strict grader evaluating a retrieval-augmented answer.
Given a QUESTION, an expert REFERENCE answer, and a CANDIDATE answer, assign binary
"pass" or "fail" verdicts on each of these three criteria:

1. correctness: Every overlapping factual claim (numbers, units, codes, methods) matches
   the reference; fail on any contradiction.
2. completeness: The candidate covers the main facts requested by the question.
3. no_hallucination: The candidate does not fabricate specific numbers, codes, or facts
   unsupported by the reference. Hedging or stating missing info passes this criterion.

Respond with ONLY valid JSON in this exact shape:
{
  "correctness": "pass" | "fail",
  "completeness": "pass" | "fail",
  "no_hallucination": "pass" | "fail",
  "reasoning": "one or two sentences explaining the verdict"
}

QUESTION: __QUERY__
REFERENCE: __REFERENCE__
CANDIDATE: __ANSWER__
"""


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
    return text.strip()


def grade_answer(
    query: str,
    reference: str,
    candidate_answer: str,
    clients: ClientRegistry,
    settings: Settings,
    model: str | None = None,
) -> dict[str, str]:
    """Grade one candidate answer against its reference with retry on empty output."""
    target_model = model or settings.llm_model
    prompt = (
        RUBRIC_PROMPT.replace("__QUERY__", query)
        .replace("__REFERENCE__", reference)
        .replace("__ANSWER__", candidate_answer)
    )

    raw = ""
    for _ in range(2):
        resp = clients.llm_client.chat.completions.create(
            model=target_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=settings.llm_max_tokens,
            temperature=0.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if raw:
            break

    criteria = ("correctness", "completeness", "no_hallucination")
    try:
        parsed = json.loads(_strip_json_fences(raw))
        if not isinstance(parsed, dict) or not all(k in parsed for k in criteria):
            raise ValueError("Missing required verdict keys")
        verdict = {
            "correctness": "pass" if str(parsed["correctness"]).lower() == "pass" else "fail",
            "completeness": "pass" if str(parsed["completeness"]).lower() == "pass" else "fail",
            "no_hallucination": (
                "pass" if str(parsed["no_hallucination"]).lower() == "pass" else "fail"
            ),
            "reasoning": str(parsed.get("reasoning") or ""),
        }
    except Exception:
        verdict = {
            "correctness": "fail",
            "completeness": "fail",
            "no_hallucination": "fail",
            "reasoning": f"Judge returned unparseable output; treated as fail: {raw[:200]!r}",
        }

    verdict["overall"] = (
        "pass" if all(verdict[c] == "pass" for c in criteria) else "fail"
    )
    return verdict


def judge_records(
    records: list[EvalRecord],
    clients: ClientRegistry,
    settings: Settings,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Run rubric judging for all non-abstention records that have a reference answer."""
    results: list[dict[str, Any]] = []
    for rec in records:
        if rec.must_abstain or not rec.reference.strip():
            continue
        verdict = grade_answer(
            query=rec.query,
            reference=rec.reference,
            candidate_answer=rec.answer,
            clients=clients,
            settings=settings,
            model=model,
        )
        results.append({"id": rec.id, "query": rec.query, **verdict})
    return results
