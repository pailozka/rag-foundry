"""Tests for generic per-cell spreadsheet routing, bio plugin, Arrow coercion, and DuckDB SQL."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from rag_foundry_ingest.classifiers import get_classifier
from rag_foundry_ingest.spreadsheet import (
    _rows_to_arrow_table,
    classify_cell,
    process_workbook,
    query_sheet,
    validate_read_only_sql,
)


def test_generic_cell_classification_and_optional_bio_classifier() -> None:
    assert classify_cell("CAL-2026-001") == "identifier"
    assert classify_cell("a1b2c3d4e5f60718293a4b5c6d7e8f901122334455667788") == "blob"
    assert (
        classify_cell(
            "Increasing preamplifier gain to 2.4x improved low-flux SNR above 4300 during hold."
        )
        == "prose"
    )
    assert classify_cell("Baseline calibration hold") == "label"

    bio_fn = get_classifier("bio_sequence")
    assert (
        classify_cell("MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTK", custom_classifiers=[bio_fn])
        == "aa_sequence"
    )
    assert (
        classify_cell("ATGCGATCGATCGATCGATCGATCGATCGATCGAT", custom_classifiers=[bio_fn])
        == "nt_sequence"
    )


def test_rows_to_arrow_table_coerces_mixed_type_columns() -> None:
    rows = [
        {"run": "R1", "reading": 42.5},
        {"run": "R2", "reading": "N/A_TYPO"},
        {"run": "R3", "reading": 43.0},
    ]
    table = _rows_to_arrow_table(rows)
    assert table is not None
    assert table.num_rows == 3
    assert table.column("reading").to_pylist() == ["42.5", "N/A_TYPO", "43.0"]


def test_process_workbook_gates_and_duckdb_query_safety(tmp_path: Path) -> None:
    xlsx = tmp_path / "test_runs.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["run_id", "temp_c", "blob_col", "notes"])
    for idx in range(1, 6):
        ws.append(
            [
                f"R-{idx}",
                40.0 + idx,
                f"{idx:048x}",
                (
                    f"Measurement run {idx} remained stable without triggering thermal fault "
                    "during extended hold."
                )
                if idx == 1
                else "Short note",
            ]
        )

    ws_big = wb.create_sheet("HugeSheet")
    ws_big.append(["id", "payload"])
    ws_big.append(["X1", "A" * 500])
    wb.save(xlsx)

    att_dir = tmp_path / "attachments"
    res = process_workbook(
        xlsx,
        doc_id="reports/test_runs_xlsx",
        attachments_dir=att_dir,
        max_scan_rows=4,  # caps Metrics to header + 3 data rows
        max_sheet_chars=400,  # Metrics (~280 chars) normal; HugeSheet (502 chars) oversized
    )

    metrics_sheet = res.sheets[0]
    assert metrics_sheet.n_rows == 3  # phantom-grid / scan-row cap respected
    assert len(metrics_sheet.prose_chunks) == 1
    assert "Metrics!D2" in res.markdown
    assert f"{1:048x}" not in res.markdown  # blobs are never dumped to Markdown

    huge_sheet = res.sheets[1]
    assert huge_sheet.oversized is True
    assert "OVERSIZED SHEET" in huge_sheet.schema_card()

    # Query Parquet attachment via DuckDB
    pq_path = Path(res.attachments[0].parquet_path)
    agg = query_sheet(pq_path, "SELECT COUNT(*) AS n, AVG(temp_c) AS avg_temp FROM sheet;")
    assert agg == [{"n": 3, "avg_temp": 42.0}]

    # Unsafe SQL statements must be rejected
    for bad_sql in (
        "DROP TABLE sheet",
        "COPY sheet TO '/tmp/out.parquet'",
        "SELECT * FROM read_parquet('/etc/passwd')",
        "SELECT 1; DELETE FROM sheet",
        "",
    ):
        with pytest.raises(ValueError):
            validate_read_only_sql(bad_sql)
