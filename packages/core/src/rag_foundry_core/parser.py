"""Parser for the structured ---RAG_METADATA--- block emitted by synthesis prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import yaml

METADATA_START = "---RAG_METADATA---"
METADATA_END = "---END_METADATA---"


@dataclass
class ParsedSynthesis:
    """Structured fields parsed from a synthesis model response."""

    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    confidence: str = "medium"
    confidence_reason: str = ""
    gaps: list[str] = field(default_factory=list)
    suggested_next_question: str = ""


def _extract_field(pattern: str, block: str, default: str = "") -> str:
    match = re.search(pattern, block, re.MULTILINE)
    return match.group(1).strip() if match else default


def _parse_citations_block(block: str) -> list[dict[str, Any]]:
    if "CITATIONS:" not in block:
        return []
    after_citations = block.split("CITATIONS:", 1)[1]
    # Stop at the next top-level key if CITATIONS appears before CONFIDENCE/GAPS/etc.
    stop_match = re.search(
        r"^(?:CONFIDENCE|CONFIDENCE_REASON|GAPS|NEXT_QUESTION):",
        after_citations,
        re.MULTILINE,
    )
    yaml_text = after_citations[: stop_match.start()] if stop_match else after_citations
    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def parse_response(raw: str) -> ParsedSynthesis:
    """Split prose from the trailing metadata block and safely parse YAML citations."""
    if METADATA_START in raw:
        prose, rest = raw.split(METADATA_START, 1)
        block = rest.split(METADATA_END, 1)[0].strip()
    else:
        prose, block = raw, ""

    citations = _parse_citations_block(block)
    gaps_raw = _extract_field(r"^GAPS:\s*(.+)$", block)
    gaps = [g.strip() for g in gaps_raw.split("|") if g.strip() and g.strip().lower() != "none"]

    confidence = _extract_field(r"^CONFIDENCE:\s*(\w+)", block, default="medium").lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"

    return ParsedSynthesis(
        answer=prose.strip(),
        citations=citations,
        confidence=confidence,
        confidence_reason=_extract_field(r"^CONFIDENCE_REASON:\s*(.+)$", block),
        gaps=gaps,
        suggested_next_question=_extract_field(r"^NEXT_QUESTION:\s*(.+)$", block),
    )
