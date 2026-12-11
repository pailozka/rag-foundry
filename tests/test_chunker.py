"""Tests for heading-aware Markdown chunking."""

from __future__ import annotations

from rag_foundry_ingest.chunker import chunk_markdown


def test_chunk_markdown_preserves_heading_breadcrumbs_and_preamble() -> None:
    md = (
        "Preamble overview paragraph that is comfortably over forty characters long.\n\n"
        "# Section One\n\n"
        "## Subsection A\n\n"
        "Detailed paragraph inside Subsection A explaining thermal limits and warm-up.\n\n"
        "### Deep Note\n\n"
        "Additional deep note paragraph exceeding the minimum chunk length threshold.\n\n"
        "## Subsection B\n\n"
        "Separate sibling subsection paragraph with sufficient length to be indexed.\n"
    )
    chunks = chunk_markdown(md)
    assert len(chunks) == 4
    assert chunks[0].heading_path == []
    assert chunks[1].heading_path == ["Section One", "Subsection A"]
    assert chunks[2].heading_path == ["Section One", "Subsection A", "Deep Note"]
    assert chunks[3].heading_path == ["Section One", "Subsection B"]
    assert [c.order for c in chunks] == [0, 1, 2, 3]


def test_chunk_markdown_splits_oversized_paragraphs_and_hashes_deterministically() -> None:
    huge = "x" * 250
    chunks_a = chunk_markdown(f"# Title\n\n{huge}", target_chars=100, max_chars=100, min_chars=20)
    chunks_b = chunk_markdown(f"# Title\n\n{huge}", target_chars=100, max_chars=100, min_chars=20)
    assert [len(c.text) for c in chunks_a] == [100, 100, 50]
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
