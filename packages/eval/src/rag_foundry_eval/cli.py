"""CLI (``rag-eval``) for golden-set metrics, rubric LLM-judge, and optional RAGAS."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import load_corpus_config
from rag_foundry_core.retrieval import HybridRetriever

from rag_foundry_eval.dataset import load_golden_set
from rag_foundry_eval.judge import judge_records
from rag_foundry_eval.ragas_eval import run_ragas
from rag_foundry_eval.runner import run_eval


def _write_report(out_dir: Path, prefix: str, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{prefix}_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval", description="rag-foundry evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("run", "judge", "ragas"):
        p = sub.add_parser(cmd)
        p.add_argument("--golden-set", type=Path, default=Path("./demo_data/golden_set.jsonl"))
        p.add_argument("--corpus", default="demo_en", help="Corpus config name or path.")
        p.add_argument("--top-k", type=int, default=5)
        p.add_argument("--out-dir", type=Path, default=Path("./eval_results"))
        if cmd == "run":
            p.add_argument("--skip-synthesis", action="store_true")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    corpus_cfg = load_corpus_config(args.corpus)
    clients = ClientRegistry(settings=settings)
    retriever = HybridRetriever(
        snapshot_dir=settings.corpus_snapshot_dir(corpus_cfg.name),
        corpus=corpus_cfg,
        clients=clients,
        settings=settings,
    )
    items = load_golden_set(args.golden_set)

    if args.command == "run":
        records, summary = run_eval(
            items=items,
            retriever=retriever,
            corpus=corpus_cfg,
            clients=clients,
            settings=settings,
            top_k=args.top_k,
            skip_synthesis=args.skip_synthesis,
        )
        payload = {
            "summary": summary.to_dict(),
            "records": [r.to_dict() for r in records],
        }
        out = _write_report(args.out_dir, "eval_run", payload)
        print(json.dumps({"report": str(out), "summary": summary.to_dict()}, indent=2))
        return 0

    records, summary = run_eval(
        items=items,
        retriever=retriever,
        corpus=corpus_cfg,
        clients=clients,
        settings=settings,
        top_k=args.top_k,
        skip_synthesis=False,
    )

    if args.command == "judge":
        verdicts = judge_records(records, clients=clients, settings=settings)
        passed = sum(1 for v in verdicts if v["overall"] == "pass")
        payload = {
            "summary": summary.to_dict(),
            "judge_pass": passed,
            "judge_total": len(verdicts),
            "verdicts": verdicts,
        }
        out = _write_report(args.out_dir, "eval_judge", payload)
        print(
            json.dumps(
                {"report": str(out), "judge_pass": passed, "judge_total": len(verdicts)},
                indent=2,
            )
        )
        return 0

    if args.command == "ragas":
        ragas_scores = run_ragas(records, settings=settings)
        payload = {"summary": summary.to_dict(), "ragas": str(ragas_scores)}
        out = _write_report(args.out_dir, "eval_ragas", payload)
        print(json.dumps({"report": str(out), "ragas": str(ragas_scores)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
