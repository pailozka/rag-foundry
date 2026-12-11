"""Content-addressed document identity and append-only version registry."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_HASH_BLOCK_SIZE = 1024 * 1024
DEFAULT_REGISTRY_PATH = Path("index/versions.jsonl")


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=UTC) if ts is not None else datetime.now(UTC)
    return dt.isoformat(timespec="seconds")


def hash_file(path: Path) -> str:
    """Compute streamed SHA-256 hex digest of a file in 1 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(_HASH_BLOCK_SIZE):
            digest.update(block)
    return digest.hexdigest()


def make_doc_id(source_path: Path, corpus_root: Path = Path("corpus")) -> str:
    """Derive a stable logical ``doc_id`` including format suffix (e.g. ``_pdf``, ``_docx``)."""
    resolved_src = Path(source_path).resolve()
    resolved_root = Path(corpus_root).resolve()
    try:
        relative = resolved_src.relative_to(resolved_root)
    except ValueError:
        relative = Path(resolved_src.name)

    ext = relative.suffix.lower().lstrip(".")
    stem_posix = relative.with_suffix("").as_posix()
    return f"{stem_posix}_{ext}" if ext else stem_posix


def bucket_of(doc_id: str, valid_buckets: set[str] | None = None) -> str:
    """Extract top-level bucket from ``doc_id`` (first path component)."""
    if "/" not in doc_id:
        return "unknown"
    head = doc_id.split("/", 1)[0]
    if valid_buckets is not None and head not in valid_buckets:
        return "unknown"
    return head or "unknown"


@dataclass
class DocIdentity:
    """Identity of one version of a source document with three separate clocks."""

    doc_id: str
    version_id: str
    source_path: str
    source_format: str
    bucket: str
    source_bytes: int
    source_mtime: str
    indexed_at: str
    content_date: str | None = None
    supersedes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def identify(
    source_path: Path,
    corpus_root: Path = Path("corpus"),
    valid_buckets: set[str] | None = None,
) -> DocIdentity:
    """Compute content-addressed identity for a file without modifying the registry."""
    src = Path(source_path)
    stat = src.stat()
    doc_id = make_doc_id(src, corpus_root)
    return DocIdentity(
        doc_id=doc_id,
        version_id=hash_file(src),
        source_path=str(src.resolve()),
        source_format=src.suffix.lower().lstrip("."),
        bucket=bucket_of(doc_id, valid_buckets=valid_buckets),
        source_bytes=stat.st_size,
        source_mtime=_utc_iso(stat.st_mtime),
        indexed_at=_utc_iso(),
    )


class VersionRegistry:
    """Append-only JSONL registry tracking every observed document version."""

    def __init__(self, path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self._records: list[dict[str, Any]] = []
        self._latest: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed line %d in %s", line_no, self.path)
                    continue
                if isinstance(rec, dict) and "doc_id" in rec:
                    self._records.append(rec)
                    self._latest[rec["doc_id"]] = rec

    def latest(self, doc_id: str) -> dict[str, Any] | None:
        """Return most recent recorded version dict for ``doc_id``, or None."""
        return self._latest.get(doc_id)

    def all_latest(self) -> dict[str, dict[str, Any]]:
        """Return mapping of ``doc_id -> latest record`` for all known documents."""
        return dict(self._latest)

    def history(self, doc_id: str) -> list[dict[str, Any]]:
        """Return every recorded version of ``doc_id`` in chronological append order."""
        return [r for r in self._records if r.get("doc_id") == doc_id]

    def is_stale(self, identity: DocIdentity) -> bool:
        """Return True if ``doc_id`` is unseen or its stored ``version_id`` differs."""
        prev = self.latest(identity.doc_id)
        if prev is None:
            return True
        return prev.get("version_id") != identity.version_id

    def record(self, identity: DocIdentity) -> tuple[DocIdentity, str]:
        """Record ``identity`` if new or updated; return ``(identity, status)``."""
        prev = self.latest(identity.doc_id)
        if prev is not None and prev.get("version_id") == identity.version_id:
            return identity, "unchanged"

        status = "new"
        if prev is not None:
            identity.supersedes = prev.get("version_id")
            status = "updated"

        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = identity.to_dict()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._records.append(rec)
        self._latest[identity.doc_id] = rec
        return identity, status
