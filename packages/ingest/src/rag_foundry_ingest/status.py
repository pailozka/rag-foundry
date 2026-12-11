"""Mutable draft/approval status providers decoupled from content-addressed caches."""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path

from rag_foundry_core.bundle_schema import StatusRecord

from rag_foundry_ingest.identity import make_doc_id


class StatusProvider(ABC):
    """Interface producing ``StatusRecord`` entries for bundle assembly."""

    @abstractmethod
    def status_records(self) -> list[StatusRecord]:
        """Return status rows keyed by ``doc_id``."""


def _parse_bool_flag(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if not val:
        return None
    if val in {"1", "true", "yes", "draft"}:
        return True
    if val in {"0", "false", "no", "approved"}:
        return False
    return None


class CsvStatusProvider(StatusProvider):
    """Load document draft/approval metadata from a headered CSV file.

    Expected columns: ``doc_path,is_draft,approved_by,approved_at``.
    ``doc_path`` is relative to ``corpus_root``.
    """

    def __init__(self, csv_path: Path, corpus_root: Path = Path("corpus")) -> None:
        self.csv_path = Path(csv_path)
        self.corpus_root = Path(corpus_root)

    def status_records(self) -> list[StatusRecord]:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Status CSV not found: {self.csv_path}")

        records_by_doc: dict[str, StatusRecord] = {}
        with open(self.csv_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rel_path = (row.get("doc_path") or "").strip()
                if not rel_path:
                    continue
                doc_id = make_doc_id(self.corpus_root / rel_path, corpus_root=self.corpus_root)
                records_by_doc[doc_id] = StatusRecord(
                    doc_id=doc_id,
                    is_draft=_parse_bool_flag(row.get("is_draft")),
                    approved_by=(row.get("approved_by") or "").strip() or None,
                    approved_at=(row.get("approved_at") or "").strip() or None,
                )
        return list(records_by_doc.values())
