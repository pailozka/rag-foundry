"""Generic per-cell spreadsheet routing to Parquet + prose Markdown + safe DuckDB queries."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
from rag_foundry_core.bundle_schema import AttachmentRecord

from rag_foundry_ingest.classifiers import CellClassifier

warnings.filterwarnings("ignore", module="openpyxl")

LONG_CELL_MIN_CHARS = 60
MAX_SHEET_CHARS = 2_000_000
MAX_SCAN_ROWS = 20_000
MAX_SCAN_COLS = 500

_BLOB_RE = re.compile(r"^[A-Za-z0-9+/=_\-:|]+$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.\-|:/]+$")
_WORD_RE = re.compile(r"[A-Za-zÀ-ž]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "not",
        "without",
        "during",
        "above",
        "below",
        "when",
        "into",
        "over",
        "after",
        "before",
        "between",
        "using",
        "used",
        "by",
        "to",
        "in",
        "on",
        "of",
        "pro",
        "při",
        "bez",
        "nebo",
        "jako",
        "jsou",
        "není",
    }
)
_ERROR_VALUES = frozenset({"#VALUE!", "#N/A", "#REF!", "#DIV/0!", "#NAME?", "#NULL!", "#NUM!"})

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|"
    r"PRAGMA|CALL|LOAD|INSTALL|READ_PARQUET|READ_CSV|READ_JSON|READ_TEXT|GLOB|HTTPFS)\b",
    re.IGNORECASE,
)


def classify_cell(
    value: str,
    custom_classifiers: list[CellClassifier] | None = None,
) -> str:
    """Classify a text cell into a routing category.

    Categories: any non-empty label returned by ``custom_classifiers``, or one of
    ``blob``, ``identifier``, ``prose``, ``label``, ``other``.
    """
    text = value.strip()
    if not text or text in _ERROR_VALUES:
        return "other"

    if custom_classifiers:
        for classifier in custom_classifiers:
            label = classifier(text)
            if label:
                return label

    if " " not in text:
        if len(text) >= 40 and _BLOB_RE.match(text):
            return "blob"
        if _IDENTIFIER_RE.match(text):
            return "identifier"

    words = _WORD_RE.findall(text.lower())
    if len(text) >= LONG_CELL_MIN_CHARS and len(words) >= 8:
        stop_ratio = sum(w in _STOPWORDS for w in words) / len(words)
        if stop_ratio >= 0.10 or any(p in text for p in (".", ";", ":")):
            return "prose"

    if len(words) >= 3:
        return "label"

    return "other"


@dataclass
class ColumnProfile:
    """Summary metadata for a single spreadsheet column."""

    name: str
    dtype: str
    non_null: int
    samples: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "non_null": self.non_null,
            "samples": self.samples,
        }


@dataclass
class SheetResult:
    """Per-sheet routing result holding Parquet table, prose chunks, and schema card."""

    sheet_name: str
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile]
    prose_chunks: list[dict[str, Any]]
    table: pa.Table | None
    oversized: bool
    error: str | None = None

    def schema_card(self) -> str:
        """Compact LLM-facing summary of sheet dimensions, columns, and sample values."""
        lines = [f"Sheet: {self.sheet_name} ({self.n_rows} rows x {self.n_cols} cols)"]
        if self.oversized:
            lines.append("  [OVERSIZED SHEET: full text export skipped; query Parquet via SQL]")
        for col in self.columns:
            sample_str = ", ".join(repr(s) for s in col.samples[:3])
            lines.append(f"  - {col.name} [{col.dtype}, {col.non_null} non-null]: {sample_str}")
        return "\n".join(lines)


@dataclass
class WorkbookResult:
    """Combined output for a processed Excel workbook."""

    doc_id: str
    markdown: str
    attachments: list[AttachmentRecord] = field(default_factory=list)
    sheets: list[SheetResult] = field(default_factory=list)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return slug or "sheet"


def _col_letter(col_idx: int) -> str:
    result = ""
    n = col_idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _rows_to_arrow_table(rows: list[dict[str, Any]]) -> pa.Table | None:
    """Build a PyArrow table coercing each column independently on mixed types."""
    if not rows:
        return None

    col_names: list[str] = []
    seen_cols: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen_cols:
                seen_cols.add(k)
                col_names.append(k)

    arrays: list[pa.Array] = []
    for col in col_names:
        values = [row.get(col) for row in rows]
        try:
            arr = pa.array(values)
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
            arr = pa.array([None if v is None else str(v) for v in values], type=pa.string())
        arrays.append(arr)

    return pa.table(dict(zip(col_names, arrays, strict=True)))


def _infer_column_dtype(categories: list[str], raw_values: list[Any]) -> str:
    non_null = [v for v in raw_values if v is not None and str(v).strip() != ""]
    if not non_null:
        return "empty"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "numeric"
    unique_cats = set(categories)
    if len(unique_cats) == 1:
        return next(iter(unique_cats))
    if "blob" in unique_cats:
        return "blob"
    if "aa_sequence" in unique_cats or "nt_sequence" in unique_cats:
        return "sequence"
    if "prose" in unique_cats:
        return "prose"
    if "identifier" in unique_cats:
        return "identifier"
    return "mixed"


def _process_sheet(
    ws: Any,
    custom_classifiers: list[CellClassifier] | None,
    max_scan_rows: int,
    max_scan_cols: int,
    max_sheet_chars: int,
) -> SheetResult:
    raw_rows: list[tuple[Any, ...]] = []
    for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
        if row_idx >= max_scan_rows:
            break
        trimmed_row = tuple(row[:max_scan_cols])
        if any(cell is not None and str(cell).strip() != "" for cell in trimmed_row):
            raw_rows.append(trimmed_row)

    if not raw_rows:
        return SheetResult(
            sheet_name=ws.title,
            n_rows=0,
            n_cols=0,
            columns=[],
            prose_chunks=[],
            table=None,
            oversized=False,
        )

    header_row = raw_rows[0]
    n_cols = len(header_row)
    headers: list[str] = []
    used_names: dict[str, int] = {}
    for idx, raw_h in enumerate(header_row):
        base = str(raw_h).strip() if raw_h is not None and str(raw_h).strip() else f"col_{idx + 1}"
        count = used_names.get(base, 0) + 1
        used_names[base] = count
        headers.append(base if count == 1 else f"{base}_{count}")

    data_rows = raw_rows[1:]
    total_chars = sum(len(str(cell)) for row in data_rows for cell in row if cell is not None)
    oversized = total_chars > max_sheet_chars

    col_values: list[list[Any]] = [[] for _ in range(n_cols)]
    col_cats: list[list[str]] = [[] for _ in range(n_cols)]
    prose_chunks: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    for r_offset, row in enumerate(data_rows, start=2):
        row_dict: dict[str, Any] = {}
        for c_idx in range(n_cols):
            val = row[c_idx] if c_idx < len(row) else None
            col_name = headers[c_idx]
            col_values[c_idx].append(val)

            if val is None or (isinstance(val, str) and not val.strip()):
                row_dict[col_name] = None
                continue

            if isinstance(val, (int, float)) and not isinstance(val, bool):
                col_cats[c_idx].append("numeric")
                row_dict[col_name] = val
                continue

            text_val = str(val).strip()
            cat = classify_cell(text_val, custom_classifiers=custom_classifiers)
            col_cats[c_idx].append(cat)
            row_dict[col_name] = text_val

            if cat == "prose" and not oversized:
                cell_ref = f"{ws.title}!{_col_letter(c_idx)}{r_offset}"
                prose_chunks.append(
                    {
                        "cell_ref": cell_ref,
                        "column": col_name,
                        "text": text_val,
                        "char_count": len(text_val),
                    }
                )
        table_rows.append(row_dict)

    profiles: list[ColumnProfile] = []
    for c_idx, name in enumerate(headers):
        vals = col_values[c_idx]
        non_null_vals = [v for v in vals if v is not None and str(v).strip() != ""]
        dtype = _infer_column_dtype(col_cats[c_idx], vals)
        if dtype in {"blob", "sequence"}:
            samples = [f"<{dtype}: {len(non_null_vals)} values in Parquet>"]
        else:
            samples = [
                v if not isinstance(v, str) or len(v) <= 60 else f"{v[:57]}..."
                for v in non_null_vals[:3]
            ]
        profiles.append(
            ColumnProfile(
                name=name,
                dtype=dtype,
                non_null=len(non_null_vals),
                samples=samples,
            )
        )

    table = _rows_to_arrow_table(table_rows)
    return SheetResult(
        sheet_name=ws.title,
        n_rows=len(data_rows),
        n_cols=n_cols,
        columns=profiles,
        prose_chunks=prose_chunks,
        table=table,
        oversized=oversized,
    )


def process_workbook(
    xlsx_path: Path,
    doc_id: str,
    attachments_dir: Path,
    custom_classifiers: list[CellClassifier] | None = None,
    max_scan_rows: int = MAX_SCAN_ROWS,
    max_scan_cols: int = MAX_SCAN_COLS,
    max_sheet_chars: int = MAX_SHEET_CHARS,
) -> WorkbookResult:
    """Route a workbook's sheets into Parquet attachments, schema cards, and prose Markdown."""
    xlsx_path = Path(xlsx_path)
    attachments_dir = Path(attachments_dir)
    attachments_dir.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    safe_doc_stem = _safe_slug(doc_id.replace("/", "__"))

    sheets: list[SheetResult] = []
    attachments: list[AttachmentRecord] = []
    md_sections: list[str] = [f"# {xlsx_path.name}"]

    try:
        for ws in wb.worksheets:
            sheet_res = _process_sheet(
                ws,
                custom_classifiers=custom_classifiers,
                max_scan_rows=max_scan_rows,
                max_scan_cols=max_scan_cols,
                max_sheet_chars=max_sheet_chars,
            )
            sheets.append(sheet_res)
            if sheet_res.n_rows == 0 and sheet_res.n_cols == 0:
                continue

            md_sections.append(f"## Schema — {sheet_res.sheet_name}\n\n{sheet_res.schema_card()}")

            if sheet_res.prose_chunks:
                notes_lines = [f"## Notes — {sheet_res.sheet_name}"]
                for chunk in sheet_res.prose_chunks:
                    notes_lines.append(
                        f"- **[{chunk['cell_ref']}]** ({chunk['column']}): {chunk['text']}"
                    )
                md_sections.append("\n\n".join(notes_lines))

            if sheet_res.table is not None:
                safe_sheet = _safe_slug(sheet_res.sheet_name)
                pq_name = f"{safe_doc_stem}__{safe_sheet}.parquet"
                parquet_path = (attachments_dir / pq_name).resolve()
                pq.write_table(sheet_res.table, parquet_path)
                attachments.append(
                    AttachmentRecord(
                        attachment_id=f"{doc_id}::{sheet_res.sheet_name}",
                        doc_id=doc_id,
                        sheet_name=sheet_res.sheet_name,
                        parquet_path=str(parquet_path),
                        n_rows=sheet_res.n_rows,
                        n_cols=sheet_res.n_cols,
                        columns=[c.to_dict() for c in sheet_res.columns],
                        schema_card=sheet_res.schema_card(),
                        oversized=sheet_res.oversized,
                    )
                )
    finally:
        wb.close()

    manifest_path = attachments_dir / f"{safe_doc_stem}.manifest.json"
    manifest_path.write_text(
        json.dumps([a.model_dump() for a in attachments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return WorkbookResult(
        doc_id=doc_id,
        markdown="\n\n".join(md_sections) + "\n",
        attachments=attachments,
        sheets=sheets,
    )


def validate_read_only_sql(sql: str) -> str:
    """Validate that ``sql`` is a single read-only SELECT/WITH query over ``sheet``."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not permitted.")
    if not re.match(r"^(?:SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("Forbidden SQL keyword or external file function detected.")
    return cleaned


def query_sheet(parquet_path: Path, sql: str, max_rows: int = 200) -> list[dict[str, Any]]:
    """Run a validated read-only SQL query against a Parquet attachment as table ``sheet``."""
    safe_sql = validate_read_only_sql(sql)
    pq_path = Path(parquet_path).resolve()
    if not pq_path.exists():
        raise FileNotFoundError(f"Parquet attachment not found: {pq_path}")

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sheet AS SELECT * FROM read_parquet(?)", [str(pq_path)])
        con.execute("SET enable_external_access = false")
        cursor = con.execute(safe_sql)
        col_names = [desc[0] for desc in (cursor.description or [])]
        rows = cursor.fetchmany(max_rows)
        return [dict(zip(col_names, row, strict=True)) for row in rows]
    finally:
        con.close()
