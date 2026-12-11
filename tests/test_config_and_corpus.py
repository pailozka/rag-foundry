"""Tests for Settings, YAML corpus loading, and bundle manifest integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rag_foundry_core.bundle_schema import (
    ATTACHMENTS_FILE,
    CHUNKS_FILE,
    DOCUMENTS_FILE,
    MANIFEST_FILE,
    STATUS_FILE,
    BundleManifest,
    sha256_file,
    verify_manifest_checksums,
)
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import list_available_corpora, load_corpus_config


def test_settings_from_env_decouples_llm_and_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.example/api/v1")
    monkeypatch.setenv("LLM_MODEL", "deepseek/chat")
    monkeypatch.setenv("EMBEDDING_API_KEY", "embed-secret")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_INDEX_ROOT", str(tmp_path / "idx"))
    monkeypatch.setenv("RAG_ENABLE_VERIFICATION", "false")

    settings = Settings.from_env()
    assert settings.llm_api_key == "llm-secret"
    assert settings.llm_base_url == "https://openrouter.example/api/v1"
    assert settings.llm_model == "deepseek/chat"
    assert settings.embedding_api_key == "embed-secret"
    assert settings.embedding_base_url == "http://127.0.0.1:11434/v1"
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.enable_verification is False
    assert settings.corpus_snapshot_dir("demo_en") == tmp_path / "idx" / "demo_en"


def test_load_demo_corpora(repo_root: Path) -> None:
    corpora_dir = repo_root / "corpora"
    assert list_available_corpora(corpora_dir) == ["demo_cs", "demo_en"]

    en = load_corpus_config("demo_en", corpora_dir=corpora_dir)
    assert en.name == "demo_en"
    assert en.language == "en"
    assert en.buckets == ["reports", "guides"]
    assert en.prompts.synthesis == "synthesis_en.md"
    assert len(en.retrieval.exact_token_patterns) == 2

    cs = load_corpus_config("demo_cs", corpora_dir=corpora_dir)
    assert cs.name == "demo_cs"
    assert cs.language == "cs"
    assert cs.prompts.synthesis == "synthesis_cs.md"


def test_load_missing_corpus_raises(repo_root: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Available" if False else "available"):
        load_corpus_config("nonexistent", corpora_dir=repo_root / "corpora")


def test_manifest_checksum_verification_and_tamper_detection(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle_v1"
    bundle_dir.mkdir()

    checksums = {}
    for fname in (DOCUMENTS_FILE, CHUNKS_FILE, ATTACHMENTS_FILE, STATUS_FILE):
        fpath = bundle_dir / fname
        fpath.write_text('{"ok": true}\n', encoding="utf-8")
        checksums[fname] = sha256_file(fpath)

    manifest = BundleManifest(
        corpus_name="demo_en",
        created_at="2026-12-11T18:00:00+00:00",
        counts={"documents": 1, "chunks": 1},
        checksums=checksums,
    )
    (bundle_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest.model_dump(), indent=2), encoding="utf-8"
    )

    verified = verify_manifest_checksums(bundle_dir)
    assert verified.corpus_name == "demo_en"

    # Tamper with chunks.jsonl and confirm checksum mismatch is caught
    (bundle_dir / CHUNKS_FILE).write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_manifest_checksums(bundle_dir)
