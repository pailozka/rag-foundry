"""Injectable OpenAI-compatible client registry for LLM and embedding calls."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from rag_foundry_core.config import Settings


class ClientRegistry:
    """Manages independent OpenAI-compatible clients for chat and embeddings.

    Accepts pre-built or fake clients via constructor injection for deterministic testing.
    Uses ``max_retries=0`` and explicit timeouts so callers control retries and degradation.
    """

    def __init__(
        self,
        settings: Settings,
        llm_client: Any | None = None,
        embedding_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self._llm_client = llm_client
        self._embedding_client = embedding_client

    @property
    def llm_client(self) -> Any:
        """Lazily build and cache the chat-completion OpenAI client."""
        if self._llm_client is None:
            self._llm_client = OpenAI(
                api_key=self.settings.llm_api_key or "missing-llm-key",
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=0,
            )
        return self._llm_client

    @property
    def embedding_client(self) -> Any:
        """Lazily build and cache the embeddings OpenAI client."""
        if self._embedding_client is None:
            self._embedding_client = OpenAI(
                api_key=self.settings.embedding_api_key or "missing-embedding-key",
                base_url=self.settings.embedding_base_url,
                timeout=self.settings.embedding_timeout_seconds,
                max_retries=0,
            )
        return self._embedding_client

    def embed_texts(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Embed one or more strings using the configured embedding client."""
        if not texts:
            return []
        target_model = model or self.settings.embedding_model
        response = self.embedding_client.embeddings.create(input=texts, model=target_model)
        return [list(item.embedding) for item in response.data]
