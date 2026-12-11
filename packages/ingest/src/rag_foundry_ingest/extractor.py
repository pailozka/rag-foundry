"""Optional JSON-Schema-guided structured metadata extraction via LLM."""

from __future__ import annotations

import json
from typing import Any

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings


def extract_structured_metadata(
    markdown: str,
    json_schema: dict[str, Any],
    clients: ClientRegistry,
    settings: Settings,
    model: str | None = None,
) -> dict[str, Any]:
    """Extract structured metadata strictly conforming to ``json_schema`` from Markdown."""
    prompt = (
        "Extract structured metadata from the document below using ONLY facts stated "
        "in the text. Never invent missing values—use null if a field is absent.\n"
        "Respond with ONLY a valid JSON object matching this JSON Schema:\n"
        f"{json.dumps(json_schema, ensure_ascii=False, indent=2)}\n\n"
        f"Document:\n{markdown}"
    )
    resp = clients.llm_client.chat.completions.create(
        model=model or settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=settings.llm_max_tokens,
        temperature=0.0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    if "```" in raw:
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
    parsed = json.loads(raw.strip())
    if not isinstance(parsed, dict):
        raise ValueError("Extracted metadata must be a JSON object")
    return parsed
