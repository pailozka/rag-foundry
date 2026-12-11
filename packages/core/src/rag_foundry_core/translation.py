"""Opt-in query translation helper for cross-lingual retrieval."""

from __future__ import annotations

import logging

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings

logger = logging.getLogger(__name__)


def maybe_translate_query(
    query: str,
    target_language: str,
    clients: ClientRegistry,
    settings: Settings,
    enabled: bool = False,
) -> str:
    """Translate ``query`` to ``target_language`` when explicitly enabled.

    Preserves technical identifiers and numbers verbatim, and falls back to the
    original query on any provider error or blank response.
    """
    if not enabled or not query.strip():
        return query

    prompt = (
        f"Translate the following search query into language '{target_language}'. "
        "Preserve all technical codes, hex identifiers, model numbers, and units verbatim. "
        "Return ONLY the translated query text.\n\n"
        f"Query: {query}"
    )
    try:
        response = clients.llm_client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
        )
        translated = (response.choices[0].message.content or "").strip()
        return translated or query
    except Exception as exc:
        logger.warning("Query translation failed, using original query: %s", exc)
        return query
