"""FastAPI web UI and SSE streaming API over rag-foundry-core."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from rag_foundry_core.augmentation import synthesize_answer, synthesize_answer_stream
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig, list_available_corpora, load_corpus_config
from rag_foundry_core.retrieval import HybridRetriever, RetrievalResult
from starlette.requests import Request

APP_DIR = Path(__file__).parent


class SearchRequest(BaseModel):
    """Payload for ``POST /api/search``."""

    query: str
    corpus: str | None = None
    top_k: int | None = None
    buckets: list[str] | None = None
    metadata_filters: dict[str, Any] | None = None
    rerank: bool = False


class ChatRequest(SearchRequest):
    """Payload for ``POST /api/chat`` and ``POST /api/chat/stream``."""

    verify: bool | None = None


def _sse_frame(event: dict[str, Any]) -> str:
    payload = dict(event)
    event_name = str(payload.pop("type", "message"))
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _serialize_hits(result: RetrievalResult) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for hit in result.hits:
        meta = hit.metadata or {}
        serialized.append(
            {
                "chunk_id": hit.chunk_id,
                "doc_id": meta.get("doc_id"),
                "heading_path": meta.get("heading_path"),
                "bucket": meta.get("bucket"),
                "is_draft": meta.get("is_draft"),
                "score": round(float(hit.score), 6),
                "text": hit.text,
            }
        )
    return serialized


def _resolve_corpora_dir(settings: Settings, corpora_dir: Path | None) -> Path:
    if corpora_dir is not None:
        return Path(corpora_dir)
    if settings.corpus_config_path is not None:
        return settings.corpus_config_path.parent
    return Path("./corpora")


def create_app(
    settings: Settings | None = None,
    clients: ClientRegistry | None = None,
    corpora_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional injected dependencies."""
    active_settings = settings or Settings.from_env()
    active_clients = clients or ClientRegistry(settings=active_settings)
    resolved_corpora_dir = _resolve_corpora_dir(active_settings, corpora_dir)

    app = FastAPI(title="rag-foundry", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

    app.state.settings = active_settings
    app.state.clients = active_clients
    app.state.corpora_dir = resolved_corpora_dir
    app.state.retriever_cache = {}

    def _default_corpus_name() -> str:
        if active_settings.corpus_config_path is not None:
            return active_settings.corpus_config_path.stem
        available = list_available_corpora(resolved_corpora_dir)
        if available:
            return available[0]
        raise HTTPException(
            status_code=404,
            detail=f"No corpus configurations found in {resolved_corpora_dir}",
        )

    def _get_corpus_and_retriever(corpus_name: str | None) -> tuple[CorpusConfig, HybridRetriever]:
        target = corpus_name or _default_corpus_name()
        cache: dict[str, tuple[CorpusConfig, HybridRetriever]] = app.state.retriever_cache
        if target in cache:
            return cache[target]

        try:
            if (
                corpus_name is None
                and active_settings.corpus_config_path is not None
                and active_settings.corpus_config_path.exists()
            ):
                cfg = load_corpus_config(active_settings.corpus_config_path)
            else:
                cfg = load_corpus_config(target, corpora_dir=resolved_corpora_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        snap_dir = active_settings.corpus_snapshot_dir(cfg.name)
        retriever = HybridRetriever(
            snapshot_dir=snap_dir,
            corpus=cfg,
            clients=active_clients,
            settings=active_settings,
        )
        cache[target] = (cfg, retriever)
        return cfg, retriever

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        available = list_available_corpora(resolved_corpora_dir)
        return templates.TemplateResponse(
            request,
            "index.html",
            context={"corpora": available},
        )

    @app.get("/health")
    def health(corpus: str | None = None) -> dict[str, Any]:
        available = list_available_corpora(resolved_corpora_dir)
        if not available and active_settings.corpus_config_path is None:
            return {
                "status": "ok",
                "corpora": [],
                "active_corpus": None,
                "index": {"chroma_ready": False, "bm25_ready": False, "chunk_count": 0},
            }
        cfg, retriever = _get_corpus_and_retriever(corpus)
        return {
            "status": "ok",
            "corpora": available,
            "active_corpus": cfg.name,
            "index": retriever.health(),
        }

    @app.get("/api/corpora")
    def api_corpora() -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for name in list_available_corpora(resolved_corpora_dir):
            cfg = load_corpus_config(name, corpora_dir=resolved_corpora_dir)
            items.append(
                {
                    "name": cfg.name,
                    "language": cfg.language,
                    "buckets": cfg.buckets,
                    "verification_enabled": cfg.verification.enabled,
                }
            )
        return items

    @app.post("/api/search")
    async def api_search(req: SearchRequest) -> dict[str, Any]:
        cfg, retriever = _get_corpus_and_retriever(req.corpus)
        result = await anyio.to_thread.run_sync(
            lambda: retriever.retrieve(
                query=req.query,
                top_k=req.top_k,
                buckets=req.buckets,
                metadata_filters=req.metadata_filters,
                rerank=req.rerank,
            )
        )
        return {
            "query": result.query,
            "corpus": cfg.name,
            "reranked": result.reranked,
            "translated_query": result.translated_query,
            "hits": _serialize_hits(result),
        }

    @app.post("/api/chat")
    async def api_chat(req: ChatRequest) -> dict[str, Any]:
        cfg, retriever = _get_corpus_and_retriever(req.corpus)

        def _run() -> dict[str, Any]:
            result = retriever.retrieve(
                query=req.query,
                top_k=req.top_k,
                buckets=req.buckets,
                metadata_filters=req.metadata_filters,
                rerank=req.rerank,
            )
            ans = synthesize_answer(
                query=req.query,
                result=result,
                corpus=cfg,
                clients=active_clients,
                settings=active_settings,
                verify=req.verify,
            )
            return {
                **ans.to_dict(),
                "corpus": cfg.name,
                "sources": _serialize_hits(result),
            }

        return await anyio.to_thread.run_sync(_run)

    @app.post("/api/chat/stream")
    async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
        cfg, retriever = _get_corpus_and_retriever(req.corpus)
        result = await anyio.to_thread.run_sync(
            lambda: retriever.retrieve(
                query=req.query,
                top_k=req.top_k,
                buckets=req.buckets,
                metadata_filters=req.metadata_filters,
                rerank=req.rerank,
            )
        )
        sources = _serialize_hits(result)
        n_docs = len({hit.metadata.get("doc_id") for hit in result.hits})

        def _events():
            yield _sse_frame(
                {
                    "type": "status",
                    "phase": "retrieved",
                    "passages": len(result.hits),
                    "documents": n_docs,
                }
            )
            for event in synthesize_answer_stream(
                query=req.query,
                result=result,
                corpus=cfg,
                clients=active_clients,
                settings=active_settings,
                verify=req.verify,
            ):
                if event.get("type") in {"done", "degraded"}:
                    event = {**event, "corpus": cfg.name, "sources": sources}
                yield _sse_frame(event)

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


def run_cli(argv: list[str] | None = None) -> int:
    """Launch the FastAPI web server with Uvicorn."""
    parser = argparse.ArgumentParser(prog="rag-web", description="Run the rag-foundry web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)
    uvicorn.run("rag_foundry_web.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0
