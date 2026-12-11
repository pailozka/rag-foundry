"""Public API exports for rag-foundry-ingest."""

from rag_foundry_ingest.bundle import BundleStats, build_bundle
from rag_foundry_ingest.chunker import Chunk, chunk_markdown
from rag_foundry_ingest.classifiers import get_classifier, list_classifiers, register_classifier
from rag_foundry_ingest.converter import (
    SUPPORTED_EXTENSIONS,
    convert_document,
    processed_markdown_path,
)
from rag_foundry_ingest.embedding_cache import EmbeddingCache
from rag_foundry_ingest.extractor import extract_structured_metadata
from rag_foundry_ingest.identity import (
    DocIdentity,
    VersionRegistry,
    hash_file,
    identify,
    make_doc_id,
)
from rag_foundry_ingest.indexer import IndexStats, build_snapshot_from_bundle
from rag_foundry_ingest.spreadsheet import (
    WorkbookResult,
    classify_cell,
    process_workbook,
    query_sheet,
    validate_read_only_sql,
)
from rag_foundry_ingest.status import CsvStatusProvider, StatusProvider

__all__ = [
    "BundleStats",
    "Chunk",
    "CsvStatusProvider",
    "DocIdentity",
    "EmbeddingCache",
    "IndexStats",
    "SUPPORTED_EXTENSIONS",
    "StatusProvider",
    "VersionRegistry",
    "WorkbookResult",
    "build_bundle",
    "build_snapshot_from_bundle",
    "chunk_markdown",
    "classify_cell",
    "convert_document",
    "extract_structured_metadata",
    "get_classifier",
    "hash_file",
    "identify",
    "list_classifiers",
    "make_doc_id",
    "process_workbook",
    "processed_markdown_path",
    "query_sheet",
    "register_classifier",
    "validate_read_only_sql",
]
