"""Public API exports for rag-foundry-core."""

from rag_foundry_core.analyzer import TextAnalyzer
from rag_foundry_core.augmentation import (
    SearchAnswer,
    synthesize_answer,
    synthesize_answer_stream,
)
from rag_foundry_core.bundle_schema import (
    AttachmentRecord,
    BundleManifest,
    ChunkRecord,
    DocumentRecord,
    StatusRecord,
    verify_manifest_checksums,
)
from rag_foundry_core.clients import ClientRegistry
from rag_foundry_core.config import Settings
from rag_foundry_core.corpus import CorpusConfig, list_available_corpora, load_corpus_config
from rag_foundry_core.parser import ParsedSynthesis, parse_response
from rag_foundry_core.retrieval import (
    HybridRetriever,
    RetrievalHit,
    RetrievalResult,
    format_results,
)
from rag_foundry_core.verify import VerificationOutcome, verify_and_redact

__all__ = [
    "AttachmentRecord",
    "BundleManifest",
    "ChunkRecord",
    "ClientRegistry",
    "CorpusConfig",
    "DocumentRecord",
    "HybridRetriever",
    "ParsedSynthesis",
    "RetrievalHit",
    "RetrievalResult",
    "SearchAnswer",
    "Settings",
    "StatusRecord",
    "TextAnalyzer",
    "VerificationOutcome",
    "format_results",
    "list_available_corpora",
    "load_corpus_config",
    "parse_response",
    "synthesize_answer",
    "synthesize_answer_stream",
    "verify_and_redact",
    "verify_manifest_checksums",
]
