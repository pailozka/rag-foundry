"""Golden-set dataset schema and loader for rag-foundry-eval."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class GoldenItem(BaseModel):
    """Single golden-set evaluation case."""

    id: str
    query: str
    reference: str = ""
    expected_doc_ids: list[str] = Field(default_factory=list)
    must_abstain: bool = False
    language: str = "en"
    buckets: list[str] | None = None


def load_golden_set(path: Path) -> list[GoldenItem]:
    """Load golden evaluation items from a JSONL file."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Golden set not found: {resolved}")

    items: list[GoldenItem] = []
    with open(resolved, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(GoldenItem.model_validate_json(stripped))
    return items
