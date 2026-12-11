"""Optional biological sequence cell classifier plugin (amino-acid & nucleotide)."""

from __future__ import annotations

from rag_foundry_ingest.classifiers import register_classifier

AA_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO*-")
NT_ALPHABET = frozenset("ACGTUN-")


def bio_sequence_classifier(value: str) -> str | None:
    """Classify strings >= 25 non-space chars with >= 95% AA/NT alphabet purity."""
    compact = "".join(value.split())
    if len(compact) < 25:
        return None
    upper = compact.upper()
    aa_frac = sum(ch in AA_ALPHABET for ch in upper) / len(upper)
    if aa_frac < 0.95:
        return None
    nt_frac = sum(ch in NT_ALPHABET for ch in upper) / len(upper)
    return "nt_sequence" if nt_frac >= 0.95 else "aa_sequence"


register_classifier("bio_sequence", bio_sequence_classifier)
