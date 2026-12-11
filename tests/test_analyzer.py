"""Tests for the shared multilingual BM25 TextAnalyzer."""

from __future__ import annotations

from rag_foundry_core.analyzer import TextAnalyzer


def test_analyzer_preserves_technical_codes() -> None:
    analyzer = TextAnalyzer()
    tokens = analyzer.tokenize(
        "Check error ERR-402 and thermal register 0xB4 or FAULT-9A1.",
        language="en",
    )
    assert "err-402" in tokens
    assert "0xb4" in tokens
    assert "fault-9a1" in tokens


def test_czech_diacritics_folding_matches_ascii_queries() -> None:
    analyzer = TextAnalyzer()
    doc_tokens = analyzer.tokenize(
        "Pravidelné čištění čočky a měření teplotní kompenzace.",
        language="cs",
        use_lemmatizer=False,
    )
    query_tokens = analyzer.tokenize(
        "cisteni cocky mereni teplotni",
        language="cs",
        use_lemmatizer=False,
    )
    for tok in query_tokens:
        assert tok in doc_tokens

    assert "merenim" in analyzer.tokenize("před měřením", language="cs", use_lemmatizer=False)
