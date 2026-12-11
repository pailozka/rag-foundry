"""Heading-aware Markdown chunker with deterministic SHA-256 chunk IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

TARGET_CHUNK_CHARS = 1800
MAX_CHUNK_CHARS = 3000
MIN_CHUNK_CHARS = 40

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    """Single Markdown chunk carrying content-addressed ID and heading breadcrumb."""

    chunk_id: str
    text: str
    heading_path: list[str] = field(default_factory=list)
    char_count: int = 0
    order: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_into_sections(markdown: str) -> list[tuple[list[str], str]]:
    matches = list(_HEADING_RE.finditer(markdown))
    if not matches:
        stripped = markdown.strip()
        return [([], stripped)] if stripped else []

    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []

    preamble = markdown[: matches[0].start()].strip()
    if preamble:
        sections.append(([], preamble))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        stack = [entry for entry in stack if entry[0] < level] + [(level, title)]

        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        body = markdown[start:end].strip()
        if body:
            sections.append(([t for _, t in stack], body))

    return sections


def _pack_paragraphs(body: str, target_chars: int, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    packed: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        if current:
            packed.append("\n\n".join(current))

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            current, current_len = [], 0
            for idx in range(0, len(para), max_chars):
                packed.append(para[idx : idx + max_chars])
            continue

        if current and current_len + len(para) + 2 > target_chars:
            flush()
            current, current_len = [], 0

        current.append(para)
        current_len += len(para) + (2 if len(current) > 1 else 0)

    flush()
    return packed


def chunk_markdown(
    markdown: str,
    target_chars: int = TARGET_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
    min_chars: int = MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Split Markdown by headings and pack paragraphs into bounded, content-hashed chunks."""
    if not markdown or not markdown.strip():
        return []

    chunks: list[Chunk] = []
    order = 0
    for heading_path, body in _split_into_sections(markdown):
        for piece in _pack_paragraphs(body, target_chars=target_chars, max_chars=max_chars):
            if len(piece) < min_chars:
                continue
            chunks.append(
                Chunk(
                    chunk_id=_hash_text(piece),
                    text=piece,
                    heading_path=heading_path,
                    char_count=len(piece),
                    order=order,
                )
            )
            order += 1
    return chunks
