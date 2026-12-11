"""Registry for pluggable custom spreadsheet cell classifiers."""

from __future__ import annotations

from collections.abc import Callable

CellClassifier = Callable[[str], str | None]

_CLASSIFIER_REGISTRY: dict[str, CellClassifier] = {}


def register_classifier(name: str, fn: CellClassifier) -> None:
    """Register a named custom cell classifier."""
    _CLASSIFIER_REGISTRY[name] = fn


def get_classifier(name: str) -> CellClassifier:
    """Retrieve a registered classifier by name, importing built-in examples if needed."""
    if name == "bio_sequence" and name not in _CLASSIFIER_REGISTRY:
        from rag_foundry_ingest.classifiers import bio_sequence  # noqa: F401
    if name not in _CLASSIFIER_REGISTRY:
        raise KeyError(
            f"Unknown cell classifier {name!r}; registered: {sorted(_CLASSIFIER_REGISTRY)}"
        )
    return _CLASSIFIER_REGISTRY[name]


def list_classifiers() -> list[str]:
    """Return sorted names of currently registered custom classifiers."""
    return sorted(_CLASSIFIER_REGISTRY)
