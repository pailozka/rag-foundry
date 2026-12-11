"""YAML corpus configuration loader and schema."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RetrievalConfig(BaseModel):
    """Per-corpus retrieval tuning parameters."""

    top_k: int = 10
    rrf_k: int = 60
    max_per_doc: int = 3
    near_dup_threshold: float = 0.95
    exact_token_boost: float = 0.05
    exact_token_patterns: list[str] = Field(default_factory=list)


class VerificationConfig(BaseModel):
    """Per-corpus claim-verification settings."""

    enabled: bool = True
    hard_token_patterns: list[str] = Field(
        default_factory=lambda: [r"\b\d+(?:\.\d+)?\b"]
    )


class MultilingualConfig(BaseModel):
    """Multilingual and cross-lingual query settings."""

    cross_lingual_translation: bool = False


class PromptsConfig(BaseModel):
    """Prompt template filenames or paths."""

    synthesis: str = "synthesis_en.md"


class CorpusConfig(BaseModel):
    """Top-level configuration for a single self-contained corpus snapshot."""

    name: str
    language: str = "en"
    buckets: list[str] = Field(default_factory=list)
    metadata_fields: list[str] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    multilingual: MultilingualConfig = Field(default_factory=MultilingualConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)


def list_available_corpora(corpora_dir: Path) -> list[str]:
    """Return sorted corpus config stems available in ``corpora_dir``."""
    if not corpora_dir.exists():
        return []
    return sorted(p.stem for p in corpora_dir.glob("*.yaml"))


def load_corpus_config(
    path_or_name: str | Path,
    corpora_dir: Path | None = None,
) -> CorpusConfig:
    """Load and validate a YAML corpus configuration by file path or corpus name."""
    candidate = Path(path_or_name)
    if candidate.exists() and candidate.is_file():
        config_path = candidate
    else:
        base_dir = corpora_dir or Path("./corpora")
        name = candidate.stem if candidate.suffix == ".yaml" else str(path_or_name)
        config_path = base_dir / f"{name}.yaml"
        if not config_path.exists():
            available = list_available_corpora(base_dir)
            raise FileNotFoundError(
                f"Corpus config not found: {config_path} (available: {available})"
            )

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "corpus" not in raw or not isinstance(raw["corpus"], dict):
        raise ValueError(f"Invalid corpus config in {config_path}: missing 'corpus' mapping")

    return CorpusConfig.model_validate(raw["corpus"])
