"""Shared offline fixtures and deterministic fake OpenAI clients for tests."""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bm25s
import chromadb
import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, RateLimitError
from rag_foundry_core.analyzer import TextAnalyzer
from rag_foundry_core.bundle_schema import (
    BM25_META_FILE,
    BM25_SUBDIR,
    CHROMA_COLLECTION_NAME,
)
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig, load_corpus_config


def make_rate_limit_error(retry_after: str | None = None) -> RateLimitError:
    """Construct an OpenAI RateLimitError with optional Retry-After header."""
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    resp = httpx.Response(429, headers=headers, request=req)
    return RateLimitError("rate limited", response=resp, body=None)


def make_timeout_error() -> APITimeoutError:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return APITimeoutError(request=req)


def make_connection_error() -> APIConnectionError:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return APIConnectionError(request=req)


class FakeEmbeddingClient:
    """Deterministic character/keyword hashing embedder (offline, zero downloads)."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    @property
    def embeddings(self) -> FakeEmbeddingClient:
        return self

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TextAnalyzer().tokenize(text, language="cs")
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def create(self, input: list[str], model: str) -> Any:
        self.calls.append(list(input))
        data = [SimpleNamespace(embedding=self._embed_one(text)) for text in input]
        return SimpleNamespace(data=data)


@dataclass
class ScriptedAction:
    """One scripted response, chunk list (for streaming), or exception."""

    content: str | list[str] | Exception


class FakeLLMClient:
    """Scripted OpenAI-compatible chat client supporting sync and stream modes."""

    def __init__(self, script: list[str | list[str] | Exception] | None = None) -> None:
        self._script = list(script or [])
        self.calls: list[dict[str, Any]] = []

    @property
    def chat(self) -> FakeLLMClient:
        return self

    @property
    def completions(self) -> FakeLLMClient:
        return self

    def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        self.calls.append({"model": model, "messages": messages, "stream": stream, **kwargs})
        if not self._script:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item

        if stream:
            pieces = item if isinstance(item, list) else [item]

            def _gen():
                for piece in pieces:
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
                    )

            return _gen()

        text = "".join(item) if isinstance(item, list) else item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )


def build_temp_snapshot(
    snapshot_dir: Path,
    chunks: list[dict[str, Any]],
    corpus: CorpusConfig,
    embedder: FakeEmbeddingClient,
) -> Path:
    """Build a real ChromaDB + bm25s snapshot on disk from chunk dicts."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    analyzer = TextAnalyzer()

    chunk_ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [dict(c["metadata"]) for c in chunks]

    vectors = embedder.create(texts, model="fake-embed").data
    embeddings = [d.embedding for d in vectors]

    client = chromadb.PersistentClient(path=str(snapshot_dir))
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
    collection.add(
        ids=chunk_ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    bm25_dir = snapshot_dir / BM25_SUBDIR
    bm25_dir.mkdir(parents=True, exist_ok=True)
    tokenized = analyzer.tokenize_corpus(texts, language=corpus.language)
    retriever = bm25s.BM25()
    retriever.index(tokenized, show_progress=False)
    retriever.save(str(bm25_dir))

    with open(bm25_dir / BM25_META_FILE, "wb") as fh:
        pickle.dump(
            {"chunk_ids": chunk_ids, "texts": texts, "metadatas": metadatas},
            fh,
        )

    return snapshot_dir


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture()
def demo_en_corpus(repo_root: Path) -> CorpusConfig:
    return load_corpus_config(repo_root / "corpora" / "demo_en.yaml")


@pytest.fixture()
def demo_cs_corpus(repo_root: Path) -> CorpusConfig:
    return load_corpus_config(repo_root / "corpora" / "demo_cs.yaml")


@pytest.fixture()
def fake_embedder() -> FakeEmbeddingClient:
    return FakeEmbeddingClient()


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_api_key="test-llm-key",
        llm_base_url="https://llm.example.invalid/v1",
        llm_model="test-llm",
        embedding_api_key="test-embed-key",
        embedding_base_url="https://embed.example.invalid/v1",
        embedding_model="test-embed",
        index_root=tmp_path / "index_store",
        enable_verification=True,
    )


@pytest.fixture()
def fake_clients(
    test_settings: Settings, fake_embedder: FakeEmbeddingClient
) -> ClientRegistry:
    return ClientRegistry(
        settings=test_settings,
        llm_client=FakeLLMClient(),
        embedding_client=fake_embedder,
    )
