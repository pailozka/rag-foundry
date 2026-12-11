"""Hybrid BM25 + dense retrieval with RRF, exact-token boost, dedup, diversity cap, and rerank."""

from __future__ import annotations

import logging
import pickle
import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import bm25s
import chromadb

from rag_foundry_core.analyzer import TextAnalyzer
from rag_foundry_core.bundle_schema import BM25_META_FILE, BM25_SUBDIR, CHROMA_COLLECTION_NAME
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig
from rag_foundry_core.translation import maybe_translate_query

logger = logging.getLogger(__name__)

_reranker_lock = threading.Lock()
_reranker_cache: dict[str, Any] = {}


@dataclass
class RetrievalHit:
    """Single retrieved passage with normalized metadata and fusion/rerank score."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class RetrievalResult:
    """Complete retrieval output passed to synthesis and verification."""

    query: str
    hits: list[RetrievalHit] = field(default_factory=list)
    reranked: bool = False
    translated_query: str | None = None


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion with deterministic tie-breaking by ``chunk_id``."""
    scores: dict[str, float] = {}
    for ranked in rankings:
        for rank, chunk_id in enumerate(ranked):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank + k)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def apply_exact_token_boost(
    scored: list[tuple[str, float]],
    texts: dict[str, str],
    query: str,
    patterns: list[str],
    boost: float = 0.05,
) -> list[tuple[str, float]]:
    """Boost chunks containing exact regex-matched tokens (e.g. fault codes) from ``query``."""
    if not scored or not patterns or boost <= 0.0:
        return scored

    matched_tokens: list[str] = []
    seen_lower: set[str] = set()
    for pat in patterns:
        try:
            regex = re.compile(pat)
        except re.error:
            continue
        for m in regex.finditer(query):
            tok = m.group(0).strip()
            low = tok.lower()
            if tok and low not in seen_lower:
                seen_lower.add(low)
                matched_tokens.append(low)

    if not matched_tokens:
        return scored

    updated: list[tuple[str, float]] = []
    for chunk_id, base_score in scored:
        text_low = texts.get(chunk_id, "").lower()
        hits = sum(1 for tok in matched_tokens if tok in text_low)
        updated.append((chunk_id, base_score + hits * boost))

    return sorted(updated, key=lambda item: (-item[1], item[0]))


def suppress_near_duplicates(
    chunk_ids: list[str],
    texts: dict[str, str],
    threshold: float = 0.95,
) -> list[str]:
    """Drop later passages whose text similarity against an already-kept passage >= threshold."""
    kept: list[str] = []
    kept_texts: list[str] = []
    for cid in chunk_ids:
        text = texts.get(cid, "")
        if any(SequenceMatcher(None, text, prev).ratio() >= threshold for prev in kept_texts):
            continue
        kept.append(cid)
        kept_texts.append(text)
    return kept


def apply_per_doc_cap(
    chunk_ids: list[str],
    metadatas: dict[str, dict[str, Any]],
    max_per_doc: int = 3,
) -> list[str]:
    """Limit how many chunks from the same ``doc_id`` appear in the final window."""
    if max_per_doc <= 0:
        return chunk_ids
    counts: dict[str, int] = {}
    selected: list[str] = []
    for cid in chunk_ids:
        doc_id = str(metadatas.get(cid, {}).get("doc_id") or cid)
        seen = counts.get(doc_id, 0)
        if seen >= max_per_doc:
            continue
        counts[doc_id] = seen + 1
        selected.append(cid)
    return selected


def format_results(result: RetrievalResult) -> str:
    """Format hits with explicit ``[doc_id | heading_path | DRAFT]`` source headers."""
    if not result.hits:
        return "(no retrieved passages)"

    blocks: list[str] = []
    for idx, hit in enumerate(result.hits, start=1):
        meta = hit.metadata or {}
        doc_id = meta.get("doc_id", "unknown")
        heading = meta.get("heading_path") or "(root)"
        if isinstance(heading, list):
            heading = " > ".join(heading) if heading else "(root)"
        draft_tag = " | DRAFT" if meta.get("is_draft") is True else ""
        header = f"[{idx}] [{doc_id} | {heading}{draft_tag}]"
        blocks.append(f"{header}\n{hit.text}")
    return "\n\n---\n\n".join(blocks)


def _matches_filters(
    meta: dict[str, Any],
    buckets: list[str] | None,
    metadata_filters: dict[str, Any] | None,
) -> bool:
    if buckets and meta.get("bucket") not in buckets:
        return False
    if metadata_filters:
        for key, expected in metadata_filters.items():
            actual = meta.get(key)
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
    return True


def _build_chroma_where(
    buckets: list[str] | None,
    metadata_filters: dict[str, Any] | None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if buckets:
        if len(buckets) == 1:
            clauses.append({"bucket": buckets[0]})
        else:
            clauses.append({"bucket": {"$in": list(buckets)}})
    if metadata_filters:
        for key, val in metadata_filters.items():
            if isinstance(val, (list, tuple, set)):
                clauses.append({key: {"$in": list(val)}})
            else:
                clauses.append({key: val})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _get_reranker(model_name: str, threads: int) -> Any | None:
    if model_name in _reranker_cache:
        return _reranker_cache[model_name]
    try:
        if threads > 0:
            import torch

            torch.set_num_threads(threads)
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name)
    except Exception as exc:
        logger.warning("Reranker unavailable (%s); falling back to RRF order.", exc)
        return None
    _reranker_cache[model_name] = model
    return model


class HybridRetriever:
    """Read-only hybrid retriever over a self-contained ChromaDB + BM25 snapshot."""

    def __init__(
        self,
        snapshot_dir: Path,
        corpus: CorpusConfig,
        clients: ClientRegistry,
        settings: Settings,
        analyzer: TextAnalyzer | None = None,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self.corpus = corpus
        self.clients = clients
        self.settings = settings
        self.analyzer = analyzer or TextAnalyzer()

        self._collection: Any | None = None
        self._bm25: Any | None = None
        self._bm25_meta: dict[str, Any] | None = None

    def _get_collection(self) -> Any:
        if self._collection is None:
            client = chromadb.PersistentClient(path=str(self.snapshot_dir))
            self._collection = client.get_collection(name=CHROMA_COLLECTION_NAME)
        return self._collection

    def _load_bm25(self) -> tuple[Any, dict[str, Any]] | tuple[None, None]:
        if self._bm25 is None:
            bm25_dir = self.snapshot_dir / BM25_SUBDIR
            meta_path = bm25_dir / BM25_META_FILE
            if bm25_dir.exists() and meta_path.exists():
                self._bm25 = bm25s.BM25.load(str(bm25_dir), mmap=True)
                with open(meta_path, "rb") as fh:
                    self._bm25_meta = pickle.load(fh)
        if self._bm25 is None or self._bm25_meta is None:
            return None, None
        return self._bm25, self._bm25_meta

    def _dense_search(
        self,
        query: str,
        fetch_k: int,
        buckets: list[str] | None,
        metadata_filters: dict[str, Any] | None,
    ) -> tuple[list[str], dict[str, str], dict[str, dict[str, Any]]]:
        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            return [], {}, {}

        query_vec = self.clients.embed_texts([query])[0]
        where = _build_chroma_where(buckets, metadata_filters)
        n_results = min(fetch_k, total)
        res = collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas"],
        )

        ids = res.get("ids", [[]])[0] or []
        docs = res.get("documents", [[]])[0] or []
        metas = res.get("metadatas", [[]])[0] or []

        texts: dict[str, str] = {}
        metadatas: dict[str, dict[str, Any]] = {}
        ranked_ids: list[str] = []
        for cid, doc, meta in zip(ids, docs, metas, strict=False):
            meta_dict = dict(meta or {})
            if not _matches_filters(meta_dict, buckets, metadata_filters):
                continue
            ranked_ids.append(cid)
            texts[cid] = doc or ""
            metadatas[cid] = meta_dict
        return ranked_ids, texts, metadatas

    def _bm25_search(
        self,
        query: str,
        fetch_k: int,
        buckets: list[str] | None,
        metadata_filters: dict[str, Any] | None,
    ) -> tuple[list[str], dict[str, str], dict[str, dict[str, Any]]]:
        bm25, meta = self._load_bm25()
        if bm25 is None or meta is None:
            return [], {}, {}

        chunk_ids: list[str] = meta["chunk_ids"]
        all_texts: list[str] = meta["texts"]
        all_metas: list[dict[str, Any]] = meta["metadatas"]
        if not chunk_ids:
            return [], {}, {}

        tokens = self.analyzer.tokenize(query, language=self.corpus.language)
        if not tokens:
            return [], {}, {}

        k = min(len(chunk_ids), max(fetch_k * 2, fetch_k))
        indices, scores = bm25.retrieve([tokens], k=k)
        row_idx = indices[0]
        row_scores = scores[0]

        ranked_ids: list[str] = []
        texts: dict[str, str] = {}
        metadatas: dict[str, dict[str, Any]] = {}
        for idx_val, score_val in zip(row_idx, row_scores, strict=False):
            idx_int = int(idx_val)
            if float(score_val) <= 0.0 or idx_int < 0 or idx_int >= len(chunk_ids):
                continue
            cid = chunk_ids[idx_int]
            m = dict(all_metas[idx_int] or {})
            if not _matches_filters(m, buckets, metadata_filters):
                continue
            ranked_ids.append(cid)
            texts[cid] = all_texts[idx_int]
            metadatas[cid] = m
            if len(ranked_ids) >= fetch_k:
                break

        return ranked_ids, texts, metadatas

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        buckets: list[str] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        rerank: bool = False,
    ) -> RetrievalResult:
        """Execute hybrid retrieval + RRF + boost + near-dup suppression + cap + optional rerank."""
        if not query.strip():
            return RetrievalResult(query=query, hits=[])

        effective_top_k = top_k or self.corpus.retrieval.top_k or self.settings.default_top_k
        fetch_k = max(effective_top_k * 4, 20)

        search_query = maybe_translate_query(
            query=query,
            target_language=self.corpus.language,
            clients=self.clients,
            settings=self.settings,
            enabled=self.corpus.multilingual.cross_lingual_translation,
        )
        translated_query = search_query if search_query != query else None

        dense_ids, dense_texts, dense_metas = self._dense_search(
            search_query, fetch_k, buckets, metadata_filters
        )
        bm25_ids, bm25_texts, bm25_metas = self._bm25_search(
            search_query, fetch_k, buckets, metadata_filters
        )

        texts = {**bm25_texts, **dense_texts}
        metadatas = {**bm25_metas, **dense_metas}
        if not texts:
            return RetrievalResult(query=query, hits=[], translated_query=translated_query)

        fused = rrf_fuse([dense_ids, bm25_ids], k=self.corpus.retrieval.rrf_k)
        boosted = apply_exact_token_boost(
            scored=fused,
            texts=texts,
            query=search_query,
            patterns=self.corpus.retrieval.exact_token_patterns,
            boost=self.corpus.retrieval.exact_token_boost,
        )
        score_map = dict(boosted)
        deduped_ids = suppress_near_duplicates(
            [cid for cid, _ in boosted],
            texts=texts,
            threshold=self.corpus.retrieval.near_dup_threshold,
        )

        did_rerank = False
        ordered_ids = deduped_ids
        if rerank and deduped_ids:
            reranker = _get_reranker(
                self.settings.reranker_model, self.settings.reranker_threads
            )
            if reranker is not None:
                with _reranker_lock:
                    pairs = [(search_query, texts[cid]) for cid in deduped_ids]
                    raw_scores = reranker.predict(pairs)
                rescored = sorted(
                    zip(deduped_ids, [float(s) for s in raw_scores], strict=False),
                    key=lambda item: (-item[1], item[0]),
                )
                ordered_ids = [cid for cid, _ in rescored]
                score_map = dict(rescored)
                did_rerank = True

        capped_ids = apply_per_doc_cap(
            ordered_ids,
            metadatas=metadatas,
            max_per_doc=self.corpus.retrieval.max_per_doc,
        )[:effective_top_k]

        hits = [
            RetrievalHit(
                chunk_id=cid,
                text=texts[cid],
                metadata=metadatas.get(cid, {}),
                score=float(score_map.get(cid, 0.0)),
            )
            for cid in capped_ids
        ]
        return RetrievalResult(
            query=query,
            hits=hits,
            reranked=did_rerank,
            translated_query=translated_query,
        )

    def health(self) -> dict[str, Any]:
        """Report snapshot readiness, chunk count, and corpus metadata."""
        collection_count = 0
        chroma_ok = False
        try:
            collection_count = self._get_collection().count()
            chroma_ok = True
        except Exception:
            chroma_ok = False

        bm25_obj, _ = self._load_bm25()
        return {
            "snapshot_dir": str(self.snapshot_dir),
            "corpus": self.corpus.name,
            "language": self.corpus.language,
            "chroma_ready": chroma_ok,
            "bm25_ready": bm25_obj is not None,
            "chunk_count": collection_count,
        }
