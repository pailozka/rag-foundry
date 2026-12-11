"""Offline tests for FastAPI web UI/SSE endpoints and dual-transport FastMCP server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeEmbeddingClient, FakeLLMClient
from fastapi.testclient import TestClient
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import load_corpus_config
from rag_foundry_core.parser import METADATA_START
from rag_foundry_ingest.bundle import build_bundle
from rag_foundry_ingest.cli import run_convert
from rag_foundry_ingest.identity import VersionRegistry
from rag_foundry_ingest.indexer import build_snapshot_from_bundle
from rag_foundry_ingest.status import CsvStatusProvider
from rag_foundry_mcp.server import RagMcpRuntime, build_mcp_server
from rag_foundry_web.app import create_app


def _build_demo_en_snapshot(
    repo_root: Path,
    tmp_path: Path,
    settings: Settings,
    embedder: FakeEmbeddingClient,
) -> Path:
    corpus_dir = repo_root / "demo_data" / "corpus"
    status_csv = repo_root / "demo_data" / "status.csv"
    corpus_cfg = load_corpus_config(repo_root / "corpora" / "demo_en.yaml")

    processed = tmp_path / "processed"
    attachments = tmp_path / "attachments"
    registry_path = tmp_path / "versions.jsonl"
    bundle_dir = tmp_path / "bundle"
    snapshot_dir = settings.corpus_snapshot_dir(corpus_cfg.name)

    run_convert(
        corpus_dir=corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        registry_path=registry_path,
        valid_buckets=set(corpus_cfg.buckets),
    )
    status_rows = CsvStatusProvider(status_csv, corpus_root=corpus_dir).status_records()
    build_bundle(
        out_dir=bundle_dir,
        corpus_name=corpus_cfg.name,
        registry=VersionRegistry(registry_path),
        corpus_root=corpus_dir,
        processed_dir=processed,
        attachments_dir=attachments,
        status_records=status_rows,
    )
    clients = ClientRegistry(settings=settings, embedding_client=embedder)
    build_snapshot_from_bundle(
        bundle_dir=bundle_dir,
        snapshot_dir=snapshot_dir,
        corpus=corpus_cfg,
        clients=clients,
        settings=settings,
        cache_path=tmp_path / "embed_cache.sqlite3",
    )
    return snapshot_dir


def _parse_sse_frames(body: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in raw_frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            payload = json.loads("\n".join(data_lines))
            payload["type"] = event_name
            frames.append(payload)
    return frames


def test_web_app_routes_and_sse_streaming(
    repo_root: Path,
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    test_settings.corpus_config_path = repo_root / "corpora" / "demo_en.yaml"
    _build_demo_en_snapshot(repo_root, tmp_path, test_settings, fake_embedder)

    synth_one_shot = (
        "ERR-402 indicates ADC burst overflow; reduce integration time by 50%.\n\n"
        "---RAG_METADATA---\n"
        "CITATIONS:\n"
        '  - doc_id: "guides/helios_fault_codes_en_md"\n'
        '    claim: "ERR-402 indicates ADC burst overflow"\n'
        "CONFIDENCE: high\n"
        "CONFIDENCE_REASON: Directly stated in fault codes guide.\n"
        "GAPS: none\n"
        "---END_METADATA---"
    )
    verify_ok = json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]})
    stream_chunks = [
        "ERR-402 indicates ADC ",
        "burst overflow; reduce integration time by 50%.",
        "\n\n---RAG_METADATA---\n",
        "CITATIONS:\n",
        '  - doc_id: "guides/helios_fault_codes_en_md"\n',
        '    claim: "ERR-402 indicates ADC burst overflow"\n',
        "CONFIDENCE: high\nCONFIDENCE_REASON: Grounded.\nGAPS: none\n---END_METADATA---",
    ]

    llm = FakeLLMClient([synth_one_shot, verify_ok, stream_chunks, verify_ok])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)
    app = create_app(
        settings=test_settings,
        clients=clients,
        corpora_dir=repo_root / "corpora",
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "rag-foundry" in home.text

    health = client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["active_corpus"] == "demo_en"
    assert health_data["index"]["chroma_ready"] is True
    assert health_data["index"]["bm25_ready"] is True
    assert health_data["index"]["chunk_count"] > 0

    corpora = client.get("/api/corpora")
    assert corpora.status_code == 200
    assert [c["name"] for c in corpora.json()] == ["demo_cs", "demo_en"]

    search = client.post(
        "/api/search",
        json={"query": "ERR-402", "buckets": ["guides"], "top_k": 3},
    )
    assert search.status_code == 200
    search_data = search.json()
    assert search_data["hits"]
    assert all(h["bucket"] == "guides" for h in search_data["hits"])
    assert any("ERR-402" in h["text"] for h in search_data["hits"])

    chat = client.post(
        "/api/chat",
        json={"query": "What is ERR-402?", "buckets": ["guides"], "top_k": 3},
    )
    assert chat.status_code == 200
    chat_data = chat.json()
    assert chat_data["degraded"] is False
    assert chat_data["confidence"] == "high"
    assert len(chat_data["citations"]) == 1
    assert len(chat_data["sources"]) > 0

    stream_resp = client.post(
        "/api/chat/stream",
        json={"query": "What is ERR-402?", "buckets": ["guides"], "top_k": 3},
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]

    events = _parse_sse_frames(stream_resp.text)
    phases = [e.get("phase") for e in events if e["type"] == "status"]
    assert "retrieved" in phases
    assert "synthesizing" in phases
    assert "verifying" in phases
    assert events[-1]["type"] == "done"
    assert len(events[-1]["sources"]) > 0

    streamed_prose = "".join(e["text"] for e in events if e["type"] == "delta")
    assert METADATA_START not in streamed_prose
    assert "ERR-402" in streamed_prose


def test_mcp_runtime_and_registered_tools(
    repo_root: Path,
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: FakeEmbeddingClient,
) -> None:
    test_settings.corpus_config_path = repo_root / "corpora" / "demo_en.yaml"
    _build_demo_en_snapshot(repo_root, tmp_path, test_settings, fake_embedder)

    synth_resp = (
        "The nominal detector temperature setpoint is 42.5 °C.\n\n"
        "---RAG_METADATA---\n"
        "CITATIONS:\n"
        '  - doc_id: "reports/2026/helios_s400_thermal_report_md"\n'
        '    claim: "Detector setpoint is 42.5 °C"\n'
        "CONFIDENCE: high\n"
        "CONFIDENCE_REASON: Found in approved thermal report.\n"
        "GAPS: none\n"
        "---END_METADATA---"
    )
    verify_ok = json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "ok"}]})
    llm = FakeLLMClient([synth_resp, verify_ok])
    clients = ClientRegistry(test_settings, llm_client=llm, embedding_client=fake_embedder)

    runtime = RagMcpRuntime(
        settings=test_settings,
        clients=clients,
        corpora_dir=repo_root / "corpora",
    )
    mcp = build_mcp_server(runtime=runtime, host="127.0.0.1", port=8001)

    async def _call_tool(name: str, args: dict[str, Any]) -> Any:
        result = await mcp.call_tool(name, args)
        # FastMCP call_tool returns a sequence of TextContent blocks or (content, meta)
        blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)

    hits = asyncio.run(_call_tool("search_docs", {"query": "42.5 °C", "top_k": 3}))
    assert isinstance(hits, list) and hits
    assert {"doc_id", "heading_path", "is_draft", "text"} <= set(hits[0].keys())

    asked = asyncio.run(
        _call_tool("ask_docs", {"query": "What is the detector setpoint?", "top_k": 3})
    )
    assert asked["confidence"] == "high"
    assert len(asked["citations"]) == 1

    sheets = asyncio.run(_call_tool("list_sheets", {}))
    assert len(sheets) == 1
    att_id = sheets[0]["attachment_id"]
    assert "CalibrationRuns" in att_id

    rows = asyncio.run(
        _call_tool(
            "query_sheet",
            {"attachment_id": att_id, "sql": "SELECT MAX(snr_ratio) AS peak_snr FROM sheet"},
        )
    )
    assert rows == [{"peak_snr": 4310}]

    # Security guardrails on runtime.query_sheet
    with pytest.raises(KeyError, match="Unknown attachment_id"):
        runtime.query_sheet("nonexistent::sheet", "SELECT * FROM sheet")

    with pytest.raises(ValueError, match="Only read-only SELECT"):
        runtime.query_sheet(att_id, "DROP TABLE sheet")
