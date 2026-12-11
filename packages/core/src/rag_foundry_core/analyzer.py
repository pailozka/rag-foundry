"""Shared BM25 text analyzer used identically at index time and query time."""

from __future__ import annotations

import re
import unicodedata

# Preserve alphanumeric/unicode words and hyphenated technical codes (e.g. ERR-402, 0xB4).
_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ž]+(?:-[0-9A-Za-zÀ-ž]+)*")
_CODE_LIKE_RE = re.compile(r"^(?:0x[0-9a-f]+|[a-z]+-[0-9a-z]+|[0-9]+(?:\.[0-9]+)?)$")

try:
    import simplemma as _simplemma
except ImportError:  # pragma: no cover - optional [cs] extra
    _simplemma = None


class TextAnalyzer:
    """Language-aware tokenizer with diacritics folding and optional Czech lemmatization."""

    @staticmethod
    def fold_diacritics(text: str) -> str:
        """Strip Unicode combining marks (NFD -> drop Mn -> NFC)."""
        normalized = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
        return unicodedata.normalize("NFC", stripped)

    def tokenize(
        self,
        text: str,
        language: str = "en",
        use_lemmatizer: bool = True,
    ) -> list[str]:
        """Tokenize text into normalized lowercase terms suitable for BM25."""
        if not text:
            return []

        lang = (language or "en").lower()
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(text.lower()):
            tok = match.group(0)
            if lang == "cs":
                # Keep technical codes intact; optionally lemmatize plain Czech words.
                if (
                    use_lemmatizer
                    and _simplemma is not None
                    and not _CODE_LIKE_RE.match(tok)
                    and "-" not in tok
                ):
                    tok = _simplemma.lemmatize(tok, lang="cs")
                tok = self.fold_diacritics(tok)
            else:
                tok = self.fold_diacritics(tok)
            if tok:
                tokens.append(tok)
        return tokens

    def tokenize_corpus(
        self,
        texts: list[str],
        language: str = "en",
        use_lemmatizer: bool = True,
    ) -> list[list[str]]:
        """Tokenize a list of passages for direct ingestion into ``bm25s``."""
        return [self.tokenize(t, language=language, use_lemmatizer=use_lemmatizer) for t in texts]
