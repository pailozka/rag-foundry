"""Dual-transport FastMCP server exposing hybrid search, verified synthesis, and DuckDB SQL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from rag_foundry_core.augmentation import synthesize_answer
from rag_foundry_core.bundle_schema import ATTACHMENTS_FILE, AttachmentRecord
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig, list_available_corpora, load_corpus_config
from rag_foundry_core.retrieval import HybridRetriever
from rag_foundry_ingest.spreadsheet import query_sheet as _query_parquet_sheet


class RagMcpRuntime:
    """Shared stateful runtime powering MCP tools over read-only corpus snapshots."""

    def __init__(
        self,
        settings: Settings | None = None,
        clients: ClientRegistry | None = None,
        corpora_dir: Path | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.clients = clients or ClientRegistry(settings=self.settings)
        if corpora_dir is not None:
            self.corpora_dir = Path(corpora_dir)
        elif self.settings.corpus_config_path is not None:
            self.corpora_dir = self.settings.corpus_config_path.parent
        else:
            self.corpora_dir = Path("./corpora")
        self._cache: dict[str, tuple[CorpusConfig, HybridRetriever]] = {}

    def _default_corpus_name(self) -> str:
        if self.settings.corpus_config_path is not None:
            return self.settings.corpus_config_path.stem
        available = list_available_corpora(self.corpora_dir)
        if available:
            return available[0]
        raise FileNotFoundError(f"No corpus configurations found in {self.corpora_dir}")

    def resolve_corpus(self, corpus: str | None = None) -> tuple[CorpusConfig, HybridRetriever]:
        """Resolve a corpus config and cached ``HybridRetriever``."""
        target = corpus or self._default_corpus_name()
        if target in self._cache:
            return self._cache[target]

        if (
            corpus is None
            and self.settings.corpus_config_path is not None
            and self.settings.corpus_config_path.exists()
        ):
            cfg = load_corpus_config(self.settings.corpus_config_path)
        else:
            cfg = load_corpus_config(target, corpora_dir=self.corpora_dir)

        snap_dir = self.settings.corpus_snapshot_dir(cfg.name)
        retriever = HybridRetriever(
            snapshot_dir=snap_dir,
            corpus=cfg,
            clients=self.clients,
            settings=self.settings,
        )
        self._cache[target] = (cfg, retriever)
        return cfg, retriever

    def _load_attachments(self, corpus: str | None = None) -> list[AttachmentRecord]:
        cfg, _ = self.resolve_corpus(corpus)
        att_path = self.settings.corpus_snapshot_dir(cfg.name) / ATTACHMENTS_FILE
        if not att_path.exists():
            return []
        records: list[AttachmentRecord] = []
        for line in att_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(AttachmentRecord.model_validate_json(line))
        return records

    def search_docs(
        self,
        query: str,
        corpus: str | None = None,
        top_k: int | None = None,
        buckets: list[str] | None = None,
        rerank: bool = False,
    ) -> list[dict[str, Any]]:
        """Hybrid dense + BM25 search returning raw passages with provenance metadata."""
        _, retriever = self.resolve_corpus(corpus)
        result = retriever.retrieve(query=query, top_k=top_k, buckets=buckets, rerank=rerank)
        return [
            {
                "chunk_id": hit.chunk_id,
                "doc_id": hit.metadata.get("doc_id"),
                "heading_path": hit.metadata.get("heading_path"),
                "bucket": hit.metadata.get("bucket"),
                "is_draft": hit.metadata.get("is_draft"),
                "score": round(float(hit.score), 6),
                "text": hit.text,
            }
            for hit in result.hits
        ]

    def ask_docs(
        self,
        query: str,
        corpus: str | None = None,
        top_k: int | None = None,
        buckets: list[str] | None = None,
        rerank: bool = False,
        verify: bool | None = None,
    ) -> dict[str, Any]:
        """Search and synthesize a grounded, post-hoc claim-verified answer."""
        cfg, retriever = self.resolve_corpus(corpus)
        result = retriever.retrieve(query=query, top_k=top_k, buckets=buckets, rerank=rerank)
        ans = synthesize_answer(
            query=query,
            result=result,
            corpus=cfg,
            clients=self.clients,
            settings=self.settings,
            verify=verify,
        )
        return ans.to_dict()

    def list_sheets(self, corpus: str | None = None) -> list[dict[str, Any]]:
        """List tabular Parquet attachments and schema cards indexed in the snapshot."""
        return [
            {
                "attachment_id": rec.attachment_id,
                "doc_id": rec.doc_id,
                "sheet_name": rec.sheet_name,
                "n_rows": rec.n_rows,
                "n_cols": rec.n_cols,
                "oversized": rec.oversized,
                "schema_card": rec.schema_card,
            }
            for rec in self._load_attachments(corpus)
        ]

    def query_sheet(
        self,
        attachment_id: str,
        sql: str,
        corpus: str | None = None,
        max_rows: int = 200,
    ) -> list[dict[str, Any]]:
        """Run a validated read-only SQL query against an indexed Parquet attachment."""
        attachments = {rec.attachment_id: rec for rec in self._load_attachments(corpus)}
        if attachment_id not in attachments:
            raise KeyError(
                f"Unknown attachment_id {attachment_id!r}; available: {sorted(attachments)}"
            )
        rec = attachments[attachment_id]
        return _query_parquet_sheet(Path(rec.parquet_path), sql=sql, max_rows=max_rows)


def build_mcp_server(
    runtime: RagMcpRuntime | None = None,
    host: str = "127.0.0.1",
    port: int = 8001,
) -> FastMCP:
    """Create a FastMCP server bound to ``runtime``."""
    active_runtime = runtime or RagMcpRuntime()
    mcp = FastMCP("rag-foundry", host=host, port=port)

    @mcp.tool()
    def search_docs(
        query: str,
        corpus: str | None = None,
        top_k: int | None = None,
        buckets: list[str] | None = None,
        rerank: bool = False,
    ) -> str:
        """Hybrid dense + BM25 search returning raw passages with doc_id, heading_path,
        and is_draft metadata without LLM synthesis.
        """
        hits = active_runtime.search_docs(
            query=query, corpus=corpus, top_k=top_k, buckets=buckets, rerank=rerank
        )
        return json.dumps(hits, indent=2, ensure_ascii=False, default=str)

    @mcp.tool()
    def ask_docs(
        query: str,
        corpus: str | None = None,
        top_k: int | None = None,
        buckets: list[str] | None = None,
        rerank: bool = False,
        verify: bool | None = None,
    ) -> str:
        """Retrieve passages and synthesize a cited, claim-verified answer with
        confidence, gaps, draft_sources_used, and graceful fallback on provider errors.
        """
        payload = active_runtime.ask_docs(
            query=query,
            corpus=corpus,
            top_k=top_k,
            buckets=buckets,
            rerank=rerank,
            verify=verify,
        )
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    @mcp.tool()
    def list_sheets(corpus: str | None = None) -> str:
        """List tabular spreadsheet Parquet attachments and their schema cards."""
        sheets = active_runtime.list_sheets(corpus=corpus)
        return json.dumps(sheets, indent=2, ensure_ascii=False, default=str)

    @mcp.tool()
    def query_sheet(
        attachment_id: str,
        sql: str,
        corpus: str | None = None,
        max_rows: int = 200,
    ) -> str:
        """Run a read-only SELECT/WITH SQL query against table ``sheet`` for an attachment_id
        returned by ``list_sheets``.
        """
        rows = active_runtime.query_sheet(
            attachment_id=attachment_id, sql=sql, corpus=corpus, max_rows=max_rows
        )
        return json.dumps(rows, indent=2, ensure_ascii=False, default=str)

    return mcp


def main(argv: list[str] | None = None) -> int:
    """CLI entry point supporting ``stdio`` and streamable ``http`` transports."""
    parser = argparse.ArgumentParser(prog="rag-mcp", description="Run the rag-foundry MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=os.getenv("MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCP_PORT", "8001")))
    parser.add_argument("--corpora-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    runtime = RagMcpRuntime(corpora_dir=args.corpora_dir)
    mcp = build_mcp_server(runtime=runtime, host=args.host, port=args.port)
    transport = "streamable-http" if args.transport == "http" else "stdio"
    mcp.run(transport=transport)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
