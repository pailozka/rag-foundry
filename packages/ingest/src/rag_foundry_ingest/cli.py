"""Unified CLI (``rag-ingest``) for document conversion, bundling, indexing, and sheet queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import load_corpus_config

from rag_foundry_ingest.bundle import build_bundle
from rag_foundry_ingest.classifiers import get_classifier
from rag_foundry_ingest.converter import SUPPORTED_EXTENSIONS, convert_document
from rag_foundry_ingest.identity import VersionRegistry, identify
from rag_foundry_ingest.indexer import build_snapshot_from_bundle
from rag_foundry_ingest.spreadsheet import query_sheet
from rag_foundry_ingest.status import CsvStatusProvider


def _iter_corpus_files(corpus_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def run_convert(
    corpus_dir: Path,
    processed_dir: Path,
    attachments_dir: Path,
    registry_path: Path,
    valid_buckets: set[str] | None = None,
    classifier_names: list[str] | None = None,
) -> dict[str, int]:
    """Scan ``corpus_dir``, register new/stale file versions, and convert them."""
    registry = VersionRegistry(registry_path)
    classifiers = [get_classifier(name) for name in (classifier_names or [])] or None
    counts = {"new": 0, "updated": 0, "unchanged": 0}

    for file_path in _iter_corpus_files(corpus_dir):
        identity = identify(file_path, corpus_root=corpus_dir, valid_buckets=valid_buckets)
        stale = registry.is_stale(identity)
        if stale:
            convert_document(
                source_path=file_path,
                corpus_root=corpus_dir,
                processed_dir=processed_dir,
                attachments_dir=attachments_dir,
                doc_id=identity.doc_id,
                custom_classifiers=classifiers,
            )
        _, status = registry.record(identity)
        counts[status] += 1

    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-ingest", description="rag-foundry offline pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Scan and convert raw documents to Markdown/Parquet.")
    p_conv.add_argument("--corpus-dir", type=Path, required=True)
    p_conv.add_argument("--processed-dir", type=Path, default=Path("./processed"))
    p_conv.add_argument("--attachments-dir", type=Path, default=Path("./attachments"))
    p_conv.add_argument("--registry", type=Path, default=Path("./index/versions.jsonl"))
    p_conv.add_argument("--classifier", action="append", default=[])

    p_bun = sub.add_parser("bundle", help="Build an immutable versioned bundle.")
    p_bun.add_argument("--corpus", required=True, help="Corpus config name or path.")
    p_bun.add_argument("--corpus-dir", type=Path, required=True)
    p_bun.add_argument("--out-dir", type=Path, required=True)
    p_bun.add_argument("--processed-dir", type=Path, default=Path("./processed"))
    p_bun.add_argument("--attachments-dir", type=Path, default=Path("./attachments"))
    p_bun.add_argument("--registry", type=Path, default=Path("./index/versions.jsonl"))
    p_bun.add_argument("--status-csv", type=Path, default=None)

    p_idx = sub.add_parser("index", help="Build Chroma + BM25 snapshot from a bundle.")
    p_idx.add_argument("--bundle-dir", type=Path, required=True)
    p_idx.add_argument("--corpus", required=True, help="Corpus config name or path.")
    p_idx.add_argument("--snapshot-dir", type=Path, default=None)
    p_idx.add_argument("--cache-db", type=Path, default=Path("./index/embedding_cache.sqlite3"))

    p_run = sub.add_parser("run", help="Run convert -> bundle -> index end-to-end.")
    p_run.add_argument("--corpus", required=True, help="Corpus config name or path.")
    p_run.add_argument("--corpus-dir", type=Path, required=True)
    p_run.add_argument("--work-dir", type=Path, default=Path("./.rag_work"))
    p_run.add_argument("--snapshot-dir", type=Path, default=None)
    p_run.add_argument("--status-csv", type=Path, default=None)
    p_run.add_argument("--classifier", action="append", default=[])

    p_ver = sub.add_parser("inspect-versions", help="Inspect version registry entries.")
    p_ver.add_argument("--registry", type=Path, default=Path("./index/versions.jsonl"))
    p_ver.add_argument("--doc-id", default=None)

    p_sql = sub.add_parser("query-sheet", help="Run a read-only SQL query against a Parquet sheet.")
    p_sql.add_argument("--parquet", type=Path, required=True)
    p_sql.add_argument("--sql", required=True)

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "convert":
        counts = run_convert(
            corpus_dir=args.corpus_dir,
            processed_dir=args.processed_dir,
            attachments_dir=args.attachments_dir,
            registry_path=args.registry,
            classifier_names=args.classifier,
        )
        print(json.dumps(counts, indent=2))
        return 0

    if args.command == "bundle":
        corpus_cfg = load_corpus_config(args.corpus)
        registry = VersionRegistry(args.registry)
        status_rows = (
            CsvStatusProvider(args.status_csv, corpus_root=args.corpus_dir).status_records()
            if args.status_csv
            else None
        )
        stats = build_bundle(
            out_dir=args.out_dir,
            corpus_name=corpus_cfg.name,
            registry=registry,
            corpus_root=args.corpus_dir,
            processed_dir=args.processed_dir,
            attachments_dir=args.attachments_dir,
            status_records=status_rows,
        )
        print(json.dumps(stats.__dict__, indent=2))
        return 0

    if args.command == "index":
        corpus_cfg = load_corpus_config(args.corpus)
        snap = args.snapshot_dir or settings.corpus_snapshot_dir(corpus_cfg.name)
        clients = ClientRegistry(settings=settings)
        stats = build_snapshot_from_bundle(
            bundle_dir=args.bundle_dir,
            snapshot_dir=snap,
            corpus=corpus_cfg,
            clients=clients,
            settings=settings,
            cache_path=args.cache_db,
        )
        print(json.dumps(stats.__dict__, indent=2))
        return 0

    if args.command == "run":
        corpus_cfg = load_corpus_config(args.corpus)
        work = Path(args.work_dir)
        processed_dir = work / "processed"
        attachments_dir = work / "attachments"
        registry_path = work / "versions.jsonl"
        bundle_dir = work / "bundle"
        cache_db = work / "embedding_cache.sqlite3"
        snap = args.snapshot_dir or settings.corpus_snapshot_dir(corpus_cfg.name)

        conv_counts = run_convert(
            corpus_dir=args.corpus_dir,
            processed_dir=processed_dir,
            attachments_dir=attachments_dir,
            registry_path=registry_path,
            valid_buckets=set(corpus_cfg.buckets) if corpus_cfg.buckets else None,
            classifier_names=args.classifier,
        )
        status_rows = (
            CsvStatusProvider(args.status_csv, corpus_root=args.corpus_dir).status_records()
            if args.status_csv
            else None
        )
        b_stats = build_bundle(
            out_dir=bundle_dir,
            corpus_name=corpus_cfg.name,
            registry=VersionRegistry(registry_path),
            corpus_root=args.corpus_dir,
            processed_dir=processed_dir,
            attachments_dir=attachments_dir,
            status_records=status_rows,
        )
        clients = ClientRegistry(settings=settings)
        i_stats = build_snapshot_from_bundle(
            bundle_dir=bundle_dir,
            snapshot_dir=snap,
            corpus=corpus_cfg,
            clients=clients,
            settings=settings,
            cache_path=cache_db,
        )
        print(
            json.dumps(
                {
                    "convert": conv_counts,
                    "bundle": b_stats.__dict__,
                    "index": i_stats.__dict__,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "inspect-versions":
        registry = VersionRegistry(args.registry)
        payload = (
            registry.history(args.doc_id)
            if args.doc_id
            else list(registry.all_latest().values())
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "query-sheet":
        rows = query_sheet(args.parquet, args.sql)
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
