"""Post-hoc batched entailment verification and span-level claim redaction."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from openai import APIConnectionError, APITimeoutError, RateLimitError

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.retrieval import RetrievalResult, format_results

logger = logging.getLogger(__name__)

# Decimal-safe sentence splitter: splits on period not flanked by digits, newline, or EOF.
_SENTENCE_RE = re.compile(r".*?(?:(?<!\d)\.(?!\d)|\n|$)")

_CITATION_MATCH_THRESHOLD = 0.6
_RATE_LIMIT_DEFAULT_DELAY_S = 8.0
_RATE_LIMIT_MAX_DELAY_S = 20.0
REDACTED_PLACEHOLDER = "[unverified claim removed]"


@dataclass
class VerificationOutcome:
    """Result of batched claim entailment verification."""

    answer: str
    redacted_count: int = 0
    checked_count: int = 0
    gaps: list[str] = field(default_factory=list)
    verification_unavailable: bool = False
    unsupported_claims: list[dict[str, Any]] = field(default_factory=list)


def split_sentences_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Return non-empty trimmed ``(start, end, sentence)`` spans without breaking decimals."""
    spans: list[tuple[int, int, str]] = []
    for match in _SENTENCE_RE.finditer(text):
        raw = match.group(0)
        if not raw or not raw.strip():
            continue
        leading_ws = len(raw) - len(raw.lstrip())
        trailing_ws = len(raw) - len(raw.rstrip())
        start = match.start() + leading_ws
        end = match.end() - trailing_ws
        if start < end:
            spans.append((start, end, text[start:end]))
    return spans


def extract_hard_tokens(text: str, patterns: list[str]) -> list[str]:
    """Extract specific numbers, units, or codes matched by ``patterns``."""
    tokens: list[str] = []
    for pat in patterns:
        try:
            regex = re.compile(pat)
        except re.error:
            continue
        tokens.extend(m.group(0) for m in regex.finditer(text))
    return tokens


def count_verifiable_claims(text: str, patterns: list[str]) -> int:
    """Count sentences containing at least one hard token."""
    return sum(
        1
        for _, _, sentence in split_sentences_with_spans(text)
        if extract_hard_tokens(sentence, patterns)
    )


def _passage_map_by_doc(result: RetrievalResult) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for hit in result.hits:
        meta = hit.metadata or {}
        doc_id = str(meta.get("doc_id") or "unknown")
        heading = meta.get("heading_path") or "(root)"
        if isinstance(heading, list):
            heading = " > ".join(heading) if heading else "(root)"
        draft_tag = " | DRAFT" if meta.get("is_draft") is True else ""
        grouped.setdefault(doc_id, []).append(f"[{doc_id} | {heading}{draft_tag}]\n{hit.text}")
    return {doc_id: "\n\n".join(parts) for doc_id, parts in grouped.items()}


def _best_evidence_for_sentence(
    sentence: str,
    citations: list[dict[str, Any]],
    doc_passages: dict[str, str],
    full_context: str,
) -> str:
    best_doc: str | None = None
    best_ratio = 0.0
    for cit in citations:
        claim = str(cit.get("claim") or "")
        doc_id = str(cit.get("doc_id") or "")
        if not claim or doc_id not in doc_passages:
            continue
        ratio = SequenceMatcher(None, sentence.lower(), claim.lower()).ratio()
        if ratio >= _CITATION_MATCH_THRESHOLD and ratio > best_ratio:
            best_ratio = ratio
            best_doc = doc_id
    return doc_passages[best_doc] if best_doc is not None else full_context


def _retry_after_seconds(err: RateLimitError) -> float:
    try:
        header = err.response.headers.get("retry-after")
        if header is not None:
            return min(float(header), _RATE_LIMIT_MAX_DELAY_S)
    except (AttributeError, TypeError, ValueError):
        pass
    return _RATE_LIMIT_DEFAULT_DELAY_S


def _parse_verdicts_json(raw: str) -> dict[int, tuple[bool, str]]:
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
    payload = json.loads(text.strip())
    verdicts = payload.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("Missing 'verdicts' list")

    parsed: dict[int, tuple[bool, str]] = {}
    for item in verdicts:
        if not isinstance(item, dict) or "index" not in item or "supported" not in item:
            continue
        idx = int(item["index"])
        supported = bool(item["supported"])
        reason = str(item.get("reason") or "")
        parsed[idx] = (supported, reason)
    return parsed


def verify_and_redact(
    answer: str,
    citations: list[dict[str, Any]],
    result: RetrievalResult,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> VerificationOutcome:
    """Verify sentences carrying hard tokens in one batched LLM entailment call.

    Degrades fail-open on API errors, rate limits, or unparseable output: keeps
    the answer unredacted and discloses ``verification unavailable`` in ``gaps``.
    """
    patterns = corpus.verification.hard_token_patterns
    spans = split_sentences_with_spans(answer)
    claim_items: list[tuple[int, int, str, str]] = []
    doc_passages = _passage_map_by_doc(result)
    full_context = format_results(result)

    for start, end, sentence in spans:
        if extract_hard_tokens(sentence, patterns):
            evidence = _best_evidence_for_sentence(sentence, citations, doc_passages, full_context)
            claim_items.append((start, end, sentence, evidence))

    if not claim_items:
        return VerificationOutcome(answer=answer)

    claims_payload = [
        {"index": idx, "claim": sentence, "evidence": evidence}
        for idx, (_, _, sentence, evidence) in enumerate(claim_items)
    ]
    prompt = (
        "You are a strict factual entailment verifier.\n"
        "For each item below, decide whether EVERY specific number, unit, identifier, "
        "or technical claim in `claim` is directly supported by its `evidence`.\n"
        "Respond with ONLY valid JSON in this exact shape:\n"
        '{"verdicts": [{"index": 0, "supported": true, "reason": "..."}]}\n\n'
        f"Items:\n{json.dumps(claims_payload, ensure_ascii=False, indent=2)}"
    )

    raw_response = ""
    for attempt in range(2):
        try:
            resp = clients.llm_client.chat.completions.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.0,
            )
            raw_response = (resp.choices[0].message.content or "").strip()
            break
        except RateLimitError as err:
            if attempt == 0:
                sleep_fn(_retry_after_seconds(err))
                continue
            logger.warning("Verification rate-limited after retry: %s", err)
            return VerificationOutcome(
                answer=answer,
                checked_count=len(claim_items),
                gaps=["Verification unavailable (provider rate limit); claims unchecked."],
                verification_unavailable=True,
            )
        except (APITimeoutError, APIConnectionError, Exception) as exc:
            logger.warning("Verification failed open: %s", exc)
            return VerificationOutcome(
                answer=answer,
                checked_count=len(claim_items),
                gaps=[f"Verification unavailable ({type(exc).__name__}); claims unchecked."],
                verification_unavailable=True,
            )

    try:
        verdicts = _parse_verdicts_json(raw_response)
    except Exception as exc:
        logger.warning("Unparseable verification JSON: %s", exc)
        return VerificationOutcome(
            answer=answer,
            checked_count=len(claim_items),
            gaps=["Verification unavailable (malformed verifier output); claims unchecked."],
            verification_unavailable=True,
        )

    unsupported: list[tuple[int, int, str, str]] = []
    for idx, (start, end, sentence, _) in enumerate(claim_items):
        supported, reason = verdicts.get(idx, (True, ""))
        if not supported:
            unsupported.append((start, end, sentence, reason))

    if not unsupported:
        return VerificationOutcome(answer=answer, checked_count=len(claim_items))

    redacted = answer
    for start, end, _, _ in sorted(unsupported, key=lambda x: x[0], reverse=True):
        redacted = f"{redacted[:start]}{REDACTED_PLACEHOLDER}{redacted[end:]}"

    gaps = [
        f"Redacted {len(unsupported)} unverified claim(s): "
        + "; ".join(reason or sent[:80] for _, _, sent, reason in unsupported)
    ]
    return VerificationOutcome(
        answer=redacted,
        redacted_count=len(unsupported),
        checked_count=len(claim_items),
        gaps=gaps,
        unsupported_claims=[
            {"claim": sent, "reason": reason} for _, _, sent, reason in unsupported
        ],
    )
