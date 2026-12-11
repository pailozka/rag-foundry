"""Environment and runtime settings for rag-foundry-core."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime configuration with independent LLM and embedding endpoints."""

    # LLM provider settings
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 120.0
    llm_max_tokens: int = 4096

    # Embedding provider settings
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_timeout_seconds: float = 60.0

    # Index & corpus paths
    index_root: Path = Field(default_factory=lambda: Path("./index_store"))
    corpus_config_path: Path | None = None
    default_top_k: int = 10

    # Optional reranker & post-hoc verification
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_threads: int = 4
    enable_verification: bool = True

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """Load settings from environment variables and an optional .env file."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        corpus_cfg = os.getenv("RAG_CORPUS_CONFIG", "").strip()
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_timeout_seconds=float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60")),
            index_root=Path(os.getenv("RAG_INDEX_ROOT", "./index_store")),
            corpus_config_path=Path(corpus_cfg) if corpus_cfg else None,
            default_top_k=int(os.getenv("RAG_DEFAULT_TOP_K", "10")),
            reranker_model=os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
            reranker_threads=int(os.getenv("RAG_RERANKER_THREADS", "4")),
            enable_verification=_env_bool("RAG_ENABLE_VERIFICATION", True),
        )

    def corpus_snapshot_dir(self, corpus_name: str) -> Path:
        """Return the directory holding the read-only snapshot for a corpus."""
        return self.index_root / corpus_name
