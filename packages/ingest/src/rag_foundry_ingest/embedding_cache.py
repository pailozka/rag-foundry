"""SQLite-backed chunk-hash embedding cache to avoid re-embedding unchanged chunks."""

from __future__ import annotations

import sqlite3
from array import array
from pathlib import Path


class EmbeddingCache:
    """Content-addressed cache keyed by ``(chunk_id, model)`` storing float32 vectors."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (chunk_id, model)
                )
                """
            )

    @staticmethod
    def _encode(vec: list[float]) -> bytes:
        return array("f", vec).tobytes()

    @staticmethod
    def _decode(blob: bytes) -> list[float]:
        arr = array("f")
        arr.frombytes(blob)
        return list(arr)

    def get_many(self, chunk_ids: list[str], model: str) -> dict[str, list[float]]:
        """Fetch cached vectors for ``chunk_ids`` matching ``model``."""
        if not chunk_ids:
            return {}
        unique_ids = list(dict.fromkeys(chunk_ids))
        found: dict[str, list[float]] = {}
        with self._connect() as con:
            # Chunk IN-queries to stay well below SQLite's parameter limit.
            for idx in range(0, len(unique_ids), 500):
                batch = unique_ids[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = con.execute(
                    f"SELECT chunk_id, vector FROM embeddings "  # noqa: S608
                    f"WHERE model = ? AND chunk_id IN ({placeholders})",
                    [model, *batch],
                ).fetchall()
                for cid, blob in rows:
                    found[cid] = self._decode(blob)
        return found

    def put_many(self, vectors: dict[str, list[float]], model: str) -> None:
        """Persist ``chunk_id -> vector`` pairs for ``model``."""
        if not vectors:
            return
        rows = [
            (cid, model, len(vec), self._encode(vec))
            for cid, vec in vectors.items()
        ]
        with self._connect() as con:
            con.executemany(
                "INSERT OR REPLACE INTO embeddings (chunk_id, model, dim, vector) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )

    def count(self, model: str | None = None) -> int:
        """Return total cached vector count (optionally filtered by model)."""
        with self._connect() as con:
            if model is None:
                row = con.execute("SELECT COUNT(*) FROM embeddings").fetchone()
            else:
                row = con.execute(
                    "SELECT COUNT(*) FROM embeddings WHERE model = ?",
                    (model,),
                ).fetchone()
            return int(row[0]) if row else 0
