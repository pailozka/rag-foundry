"""Document conversion (Markdown/TXT native, XLSX routing, Docling PDF/DOCX, LibreOffice)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from rag_foundry_ingest.classifiers import CellClassifier
from rag_foundry_ingest.spreadsheet import process_workbook

SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".docx", ".doc", ".xlsx", ".xls"})


def processed_markdown_path(
    source_path: Path,
    corpus_root: Path,
    processed_dir: Path,
) -> Path:
    """Compute canonical cached Markdown output path mirroring ``corpus_root``."""
    resolved_src = Path(source_path).resolve()
    resolved_root = Path(corpus_root).resolve()
    try:
        rel = resolved_src.relative_to(resolved_root)
    except ValueError:
        rel = Path(resolved_src.name)

    ext = rel.suffix.lower().lstrip(".")
    md_name = f"{rel.stem}_{ext}.md" if ext else f"{rel.stem}.md"
    return Path(processed_dir) / rel.parent / md_name


def convert_legacy_office(src_path: Path, out_dir: Path) -> Path:
    """Convert legacy ``.doc``/``.xls`` to ``.docx``/``.xlsx`` via headless LibreOffice."""
    src_path = Path(src_path)
    out_dir = Path(out_dir)
    ext = src_path.suffix.lower()
    if ext == ".doc":
        target_fmt = "docx"
    elif ext == ".xls":
        target_fmt = "xlsx"
    else:
        raise ValueError(f"Unsupported legacy format: {src_path.suffix}")

    expected = out_dir / f"{src_path.stem}.{target_fmt}"
    if expected.exists():
        return expected

    lo_bin = shutil.which("libreoffice")
    if lo_bin is None:
        raise RuntimeError(
            f"LibreOffice is required to convert {src_path.name} ({ext} -> .{target_fmt}), "
            "but 'libreoffice' was not found on PATH."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [lo_bin, "--headless", "--convert-to", target_fmt, "--outdir", str(out_dir), str(src_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    if not expected.exists():
        raise RuntimeError(f"LibreOffice did not produce expected file: {expected}")
    return expected


def _convert_with_docling(doc_path: Path) -> str:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            f"Converting {doc_path.name} requires the optional [docling] extra: "
            "pip install 'rag-foundry-ingest[docling]'"
        ) from exc

    converter = DocumentConverter()
    result = converter.convert(str(doc_path))
    return result.document.export_to_markdown()


def convert_document(
    source_path: Path,
    corpus_root: Path,
    processed_dir: Path,
    attachments_dir: Path,
    doc_id: str,
    custom_classifiers: list[CellClassifier] | None = None,
) -> Path:
    """Convert one supported document to cached Markdown (and Parquet for spreadsheets)."""
    src = Path(source_path)
    ext = src.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension {ext!r} for {src}")

    out_md = processed_markdown_path(src, corpus_root=corpus_root, processed_dir=processed_dir)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    if ext in {".md", ".txt"}:
        text = src.read_text(encoding="utf-8")
        out_md.write_text(text, encoding="utf-8")
        return out_md

    if ext == ".xls":
        modern = convert_legacy_office(src, out_dir=src.parent)
        wb_res = process_workbook(
            modern,
            doc_id=doc_id,
            attachments_dir=attachments_dir,
            custom_classifiers=custom_classifiers,
        )
        out_md.write_text(wb_res.markdown, encoding="utf-8")
        return out_md

    if ext == ".xlsx":
        wb_res = process_workbook(
            src,
            doc_id=doc_id,
            attachments_dir=attachments_dir,
            custom_classifiers=custom_classifiers,
        )
        out_md.write_text(wb_res.markdown, encoding="utf-8")
        return out_md

    if ext == ".doc":
        modern = convert_legacy_office(src, out_dir=src.parent)
        md_text = _convert_with_docling(modern)
        out_md.write_text(md_text, encoding="utf-8")
        return out_md

    md_text = _convert_with_docling(src)
    out_md.write_text(md_text, encoding="utf-8")
    return out_md
