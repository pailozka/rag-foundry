"""Atomic snapshot indexer building ChromaDB + BM25 from an immutable bundle."""

from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import bm25s
import chromadb
from rag_foundry_core.analyzer import TextAnalyzer
from rag_foundry_core.bundle_schema import (
    ATTACHMENTS_FILE,
    BM25_META_FILE,
    BM25_SUBDIR,
    CHROMA_COLLECTION_NAME,
    CHUNKS_FILE,
    STATUS_FILE,
    ChunkRecord,
    StatusRecord,
    verify_manifest_checksums,
)
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig

from rag_foundry_ingest.embedding_cache import EmbeddingCache


@dataclass
class IndexStats:
    """Counters summarizing an atomic snapshot build."""

    chunks_indexed: int
    cache_hits: int
    cache_misses: int
    snapshot_dir: str


def _load_chunks(path: Path) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    if not path.exists():
        return chunks
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(ChunkRecord.model_validate_json(line))
    return chunks


def _load_status_map(path: Path) -> dict[str, StatusRecord]:
    status_map: dict[str, StatusRecord] = {}
    if not path.exists():
        return status_map
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = StatusRecord.model_validate_json(line)
                status_map[rec.doc_id] = rec
    return status_map


def _sanitize_metadata(chunk: ChunkRecord, status: StatusRecord | None) -> dict[str, Any]:
    """Build Chroma-safe flat metadata (str/int/float/bool only; no None or lists)."""
    meta: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "version_id": chunk.version_id,
        "bucket": chunk.bucket,
        "heading_path": " > ".join(chunk.heading_path) if chunk.heading_path else "",
        "order": int(chunk.order),
        "char_count": int(chunk.char_count),
        "is_draft_known": status is not None and status.is_draft is not None,
    }
    if status is not None and status.is_draft is not None:
        meta["is_draft"] = bool(status.is_draft)

    for key, val in chunk.extra.items():
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            meta[key] = val
        elif isinstance(val, list):
            meta[key] = ", ".join(str(v) for v in val)
        else:
            meta[key] = json.dumps(val, ensure_ascii=False)
    return meta


def build_snapshot_from_bundle(
    bundle_dir: Path,
    snapshot_dir: Path,
    corpus: CorpusConfig,
    clients: ClientRegistry,
    settings: Settings,
    cache_path: Path | None = None,
    batch_size: int = 64,
    max_embed_chars: int | None = None,
) -> IndexStats:
    """Verify a bundle, embed cache-missing chunks, and atomically swap a serving snapshot."""
    bundle_dir = Path(bundle_dir)
    snapshot_dir = Path(snapshot_dir)
    verify_manifest_checksums(bundle_dir)

    chunks = _load_chunks(bundle_dir / CHUNKS_FILE)
    status_map = _load_status_map(bundle_dir / STATUS_FILE)
    embed_model = settings.embedding_model

    cache = EmbeddingCache(cache_path) if cache_path is not None else None
    chunk_ids = [c.chunk_id for c in chunks]
    cached_vecs = cache.get_many(chunk_ids, model=embed_model) if cache is not None else {}

    missing = [c for c in chunks if c.chunk_id not in cached_vecs]
    if max_embed_chars is not None:
        missing_chars = sum(len(c.text) for c in missing)
        if missing_chars > max_embed_chars:
            raise ValueError(
                f"Embedding budget exceeded: {missing_chars} chars > limit {max_embed_chars}"
            )

    newly_embedded: dict[str, list[float]] = {}
    for idx in range(0, len(missing), batch_size):
        batch = missing[idx : idx + batch_size]
        vecs = clients.embed_texts([c.text for c in batch], model=embed_model)
        for chunk, vec in zip(batch, vecs, strict=True):
            newly_embedded[chunk.chunk_id] = vec

    if cache is not None and newly_embedded:
        cache.put_many(newly_embedded, model=embed_model)

    all_vectors = {**cached_vecs, **newly_embedded}
    texts = [c.text for c in chunks]
    metadatas = [_sanitize_metadata(c, status_map.get(c.doc_id)) for c in chunks]
    embeddings = [all_vectors[c.chunk_id] for c in chunks]

    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = snapshot_dir.parent / f".staging_{snapshot_dir.name}_{uuid4().hex[:8]}"
    backup_dir = snapshot_dir.parent / f".backup_{snapshot_dir.name}_{uuid4().hex[:8]}"

    try:
        staging_dir.mkdir(parents=True, exist_ok=False)

        chroma_client = chromadb.PersistentClient(path=str(staging_dir))
        collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        if chunks:
            for idx in range(0, len(chunks), batch_size):
                collection.add(
                    ids=chunk_ids[idx : idx + batch_size],
                    documents=texts[idx : idx + batch_size],
                    metadatas=metadatas[idx : idx + batch_size],
                    embeddings=embeddings[idx : idx + batch_size],
                )
        del collection
        del chroma_client

        bm25_dir = staging_dir / BM25_SUBDIR
        bm25_dir.mkdir(parents=True, exist_ok=True)
        if chunks:
            tokenized = TextAnalyzer().tokenize_corpus(texts, language=corpus.language)
            bm25_index = bm25s.BM25()
            bm25_index.index(tokenized, show_progress=False)
            bm25_index.save(str(bm25_dir))

        with open(bm25_dir / BM25_META_FILE, "wb") as fh:
            pickle.dump(
                {"chunk_ids": chunk_ids, "texts": texts, "metadatas": metadatas},
                fh,
            )

        att_src = bundle_dir / ATTACHMENTS_FILE
        if att_src.exists():
            shutil.copy2(att_src, staging_dir / ATTACHMENTS_FILE)

        had_existing = snapshot_dir.exists()
        if had_existing:
            snapshot_dir.rename(backup_dir)
        staging_dir.rename(snapshot_dir)
        if had_existing and backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if not snapshot_dir.exists() and backup_dir.exists():
            backup_dir.rename(snapshot_dir)
        raise

    return IndexStats(
        chunks_indexed=len(chunks),
        cache_hits=len(cached_vecs),
        cache_misses=len(missing),
        snapshot_dir=str(snapshot_dir),
    )
