"""Grounded answer synthesis with two-phase SSE streaming and graceful degradation."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, RateLimitError

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.parser import METADATA_START, ParsedSynthesis, parse_response
from rag_foundry_core.retrieval import RetrievalResult, format_results
from rag_foundry_core.verify import (
    count_verifiable_claims,
    extract_hard_tokens,
    verify_and_redact,
)

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class SearchAnswer:
    """Final grounded answer payload shared by JSON API, SSE stream, and MCP tools."""

    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    confidence: str = "medium"
    confidence_reason: str = ""
    gaps: list[str] = field(default_factory=list)
    suggested_next_question: str = ""
    draft_sources_used: bool = False
    degraded: bool = False
    verification_unavailable: bool = False
    redacted_claims: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_synthesis_prompt(corpus: CorpusConfig) -> str:
    """Load the corpus's synthesis prompt template from package prompts or custom path."""
    candidate = Path(corpus.prompts.synthesis)
    if candidate.exists() and candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    packaged = PROMPTS_DIR / corpus.prompts.synthesis
    if packaged.exists():
        return packaged.read_text(encoding="utf-8")
    return (PROMPTS_DIR / "synthesis_en.md").read_text(encoding="utf-8")


def _draft_sources_present(result: RetrievalResult, citations: list[dict[str, Any]]) -> bool:
    draft_doc_ids = {
        str(hit.metadata.get("doc_id"))
        for hit in result.hits
        if hit.metadata.get("is_draft") is True
    }
    if not draft_doc_ids:
        return False
    if not citations:
        return True
    cited_ids = {str(c.get("doc_id")) for c in citations if c.get("doc_id")}
    return bool(cited_ids & draft_doc_ids) or bool(draft_doc_ids)


def _degraded_answer(
    reason: str,
    formatted_context: str,
    gap: str,
    draft_sources_used: bool,
) -> SearchAnswer:
    return SearchAnswer(
        answer=(
            f"{reason} — returning raw retrieved passages without LLM synthesis.\n\n"
            f"{formatted_context}"
        ),
        citations=[],
        confidence="low",
        confidence_reason=f"{reason}; confidence could not be assessed.",
        gaps=[gap],
        suggested_next_question="",
        draft_sources_used=draft_sources_used,
        degraded=True,
    )


def _retry_missing_citations(
    clients: ClientRegistry,
    model: str,
    system_prompt: str,
    query: str,
    formatted_context: str,
    raw_output: str,
    parsed: ParsedSynthesis,
    corpus: CorpusConfig,
    max_tokens: int,
) -> ParsedSynthesis:
    if parsed.citations or not extract_hard_tokens(
        parsed.answer, corpus.verification.hard_token_patterns
    ):
        return parsed

    resp = clients.llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Query: {query}\n\nRetrieved passages:\n{formatted_context}",
            },
            {"role": "assistant", "content": raw_output},
            {
                "role": "user",
                "content": (
                    "Your answer included specific numbers or technical identifiers, "
                    "but the CITATIONS list was missing or invalid YAML. Return ONLY the "
                    f"{METADATA_START} ... ---END_METADATA--- block with valid CITATIONS."
                ),
            },
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    retry_raw = (resp.choices[0].message.content or "").strip()
    if retry_raw:
        retry_parsed = parse_response(retry_raw)
        if retry_parsed.citations:
            parsed.citations = retry_parsed.citations
    return parsed


def _finalize_answer(
    parsed: ParsedSynthesis,
    result: RetrievalResult,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    should_verify: bool,
) -> SearchAnswer:
    final_text = parsed.answer
    gaps = list(parsed.gaps)
    confidence = parsed.confidence
    confidence_reason = parsed.confidence_reason
    verification_unavailable = False
    redacted_claims = 0

    if should_verify and final_text:
        outcome = verify_and_redact(
            answer=final_text,
            citations=parsed.citations,
            result=result,
            corpus=corpus,
            clients=clients,
            settings=settings,
        )
        final_text = outcome.answer
        gaps.extend(outcome.gaps)
        verification_unavailable = outcome.verification_unavailable
        redacted_claims = outcome.redacted_count
        if redacted_claims > 0:
            confidence = "low"
            confidence_reason = (
                f"{confidence_reason}; downgraded because {redacted_claims} "
                "unverified claim(s) were redacted."
            ).strip("; ")
        elif verification_unavailable:
            confidence_reason = (
                f"{confidence_reason}; post-hoc verification was unavailable."
            ).strip("; ")

    return SearchAnswer(
        answer=final_text,
        citations=parsed.citations,
        confidence=confidence,
        confidence_reason=confidence_reason,
        gaps=gaps,
        suggested_next_question=parsed.suggested_next_question,
        draft_sources_used=_draft_sources_present(result, parsed.citations),
        degraded=False,
        verification_unavailable=verification_unavailable,
        redacted_claims=redacted_claims,
    )


def synthesize_answer(
    query: str,
    result: RetrievalResult,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    verify: bool | None = None,
    model: str | None = None,
) -> SearchAnswer:
    """Synthesize a grounded, verified answer from retrieved passages."""
    if not result.hits:
        return SearchAnswer(
            answer="No relevant passages were found in the indexed corpus to answer this query.",
            citations=[],
            confidence="low",
            confidence_reason="No retrieved passages.",
            gaps=["No matching documents in index."],
            suggested_next_question="",
            draft_sources_used=False,
            degraded=False,
        )

    target_model = model or settings.llm_model
    system_prompt = load_synthesis_prompt(corpus)
    formatted_context = format_results(result)
    draft_present = _draft_sources_present(result, [])
    should_verify = (
        settings.enable_verification and corpus.verification.enabled
        if verify is None
        else verify
    )

    try:
        response = clients.llm_client.chat.completions.create(
            model=target_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nRetrieved passages:\n{formatted_context}",
                },
            ],
            max_tokens=settings.llm_max_tokens,
            temperature=0.0,
        )
        raw = response.choices[0].message.content or ""
    except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
        logger.warning("Synthesis API failed (%s); degrading to raw passages.", exc)
        return _degraded_answer(
            reason=f"Synthesis unavailable ({type(exc).__name__})",
            formatted_context=formatted_context,
            gap=f"LLM synthesis failed ({type(exc).__name__}).",
            draft_sources_used=draft_present,
        )
    except Exception as exc:
        logger.warning("Unexpected synthesis failure (%s); degrading.", exc)
        return _degraded_answer(
            reason=f"Synthesis unavailable ({type(exc).__name__})",
            formatted_context=formatted_context,
            gap=f"LLM synthesis failed ({type(exc).__name__}).",
            draft_sources_used=draft_present,
        )

    if not raw.strip():
        return _degraded_answer(
            reason="Synthesis returned an empty response",
            formatted_context=formatted_context,
            gap="Model returned empty content (e.g. token budget exhausted).",
            draft_sources_used=draft_present,
        )

    parsed = parse_response(raw)
    try:
        parsed = _retry_missing_citations(
            clients=clients,
            model=target_model,
            system_prompt=system_prompt,
            query=query,
            formatted_context=formatted_context,
            raw_output=raw,
            parsed=parsed,
            corpus=corpus,
            max_tokens=settings.llm_max_tokens,
        )
    except Exception as exc:
        logger.warning("Citation retry failed (%s); continuing with parsed response.", exc)

    return _finalize_answer(
        parsed=parsed,
        result=result,
        corpus=corpus,
        clients=clients,
        settings=settings,
        should_verify=should_verify,
    )


def synthesize_answer_stream(
    query: str,
    result: RetrievalResult,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    verify: bool | None = None,
    model: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Two-phase SSE event stream: live prose deltas followed by verified ``done`` payload."""
    if not result.hits:
        empty = SearchAnswer(
            answer="No relevant passages were found in the indexed corpus to answer this query.",
            citations=[],
            confidence="low",
            confidence_reason="No retrieved passages.",
            gaps=["No matching documents in index."],
            suggested_next_question="",
            draft_sources_used=False,
        )
        yield {"type": "done", **empty.to_dict()}
        return

    target_model = model or settings.llm_model
    system_prompt = load_synthesis_prompt(corpus)
    formatted_context = format_results(result)
    draft_present = _draft_sources_present(result, [])
    should_verify = (
        settings.enable_verification and corpus.verification.enabled
        if verify is None
        else verify
    )

    yield {"type": "status", "phase": "synthesizing"}

    raw_chunks: list[str] = []
    pending = ""
    holdback = len(METADATA_START)
    metadata_reached = False

    try:
        stream = clients.llm_client.chat.completions.create(
            model=target_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nRetrieved passages:\n{formatted_context}",
                },
            ],
            max_tokens=settings.llm_max_tokens,
            temperature=0.0,
            stream=True,
        )
        for event in stream:
            if not event.choices:
                continue
            delta = getattr(event.choices[0].delta, "content", None) or ""
            if not delta:
                continue
            raw_chunks.append(delta)
            if metadata_reached:
                continue
            pending += delta
            if METADATA_START in pending:
                before, _ = pending.split(METADATA_START, 1)
                if before:
                    yield {"type": "delta", "text": before}
                pending = ""
                metadata_reached = True
            elif len(pending) > holdback:
                emit = pending[:-holdback]
                pending = pending[-holdback:]
                if emit:
                    yield {"type": "delta", "text": emit}

        if not metadata_reached and pending:
            yield {"type": "delta", "text": pending}
    except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
        logger.warning("Streaming synthesis failed (%s); degrading.", exc)
        degraded = _degraded_answer(
            reason=f"Synthesis unavailable ({type(exc).__name__})",
            formatted_context=formatted_context,
            gap=f"LLM synthesis failed ({type(exc).__name__}).",
            draft_sources_used=draft_present,
        )
        yield {"type": "degraded", **degraded.to_dict()}
        return
    except Exception as exc:
        logger.warning("Unexpected streaming failure (%s); degrading.", exc)
        degraded = _degraded_answer(
            reason=f"Synthesis unavailable ({type(exc).__name__})",
            formatted_context=formatted_context,
            gap=f"LLM synthesis failed ({type(exc).__name__}).",
            draft_sources_used=draft_present,
        )
        yield {"type": "degraded", **degraded.to_dict()}
        return

    raw = "".join(raw_chunks)
    if not raw.strip():
        degraded = _degraded_answer(
            reason="Synthesis returned an empty response",
            formatted_context=formatted_context,
            gap="Model returned empty content (e.g. token budget exhausted).",
            draft_sources_used=draft_present,
        )
        yield {"type": "degraded", **degraded.to_dict()}
        return

    parsed = parse_response(raw)
    try:
        parsed = _retry_missing_citations(
            clients=clients,
            model=target_model,
            system_prompt=system_prompt,
            query=query,
            formatted_context=formatted_context,
            raw_output=raw,
            parsed=parsed,
            corpus=corpus,
            max_tokens=settings.llm_max_tokens,
        )
    except Exception as exc:
        logger.warning("Citation retry failed during stream (%s); keeping streamed prose.", exc)

    if should_verify:
        n_claims = count_verifiable_claims(
            parsed.answer, corpus.verification.hard_token_patterns
        )
        if n_claims > 0:
            yield {"type": "status", "phase": "verifying", "claims": n_claims}

    final = _finalize_answer(
        parsed=parsed,
        result=result,
        corpus=corpus,
        clients=clients,
        settings=settings,
        should_verify=should_verify,
    )
    yield {"type": "done", **final.to_dict()}
