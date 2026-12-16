"""Metadata quality analyzer for normalized chunks."""

from collections import defaultdict
from typing import Any

from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding


def _matches_expected_type(value: Any, expected_type: Any) -> bool:
    """Check whether a metadata value matches the configured expected type."""
    if expected_type is int and isinstance(value, bool):
        return False
    if isinstance(expected_type, type):
        return isinstance(value, expected_type)
    return False


def analyze_metadata(
    chunks: list[NormalizedChunk],
    config: InspectorConfig,
) -> tuple[list[DiagnosticFinding], int]:
    """Inspect chunks for missing required metadata keys and type mismatches.

    Returns a tuple of (findings, issue_count).
    """
    required_keys: list[str] = getattr(config, "required_metadata", []) or []
    expected_types: dict[str, Any] = getattr(config, "metadata_types", {}) or {}

    if not chunks or (not required_keys and not expected_types):
        return [], 0

    findings: list[DiagnosticFinding] = []
    issue_count = 0
    missing_by_key: dict[str, list[int]] = defaultdict(list)
    mismatched_by_key: dict[str, list[int]] = defaultdict(list)

    for chunk in chunks:
        metadata = chunk.metadata

        for key in required_keys:
            if key not in metadata or metadata[key] is None:
                missing_by_key[key].append(chunk.index)

        for key, expected_type in expected_types.items():
            if key in metadata and metadata[key] is not None:
                if not _matches_expected_type(metadata[key], expected_type):
                    mismatched_by_key[key].append(chunk.index)

    for key, indices in missing_by_key.items():
        issue_count += len(indices)
        findings.append(
            DiagnosticFinding(
                category="metadata",
                severity="medium",
                message=(
                    f"Missing or null required metadata key '{key}' in "
                    f"{len(indices)} chunk(s)."
                ),
                document_indices=indices,
                recommendation=(
                    f"Populate '{key}' during ingestion or document splitting "
                    "before indexing."
                ),
            )
        )

    for key, indices in mismatched_by_key.items():
        issue_count += len(indices)
        expected_type = expected_types[key]
        type_name = getattr(expected_type, "__name__", str(expected_type))
        findings.append(
            DiagnosticFinding(
                category="metadata",
                severity="low",
                message=(
                    f"Metadata key '{key}' expected type '{type_name}' in "
                    f"{len(indices)} chunk(s)."
                ),
                document_indices=indices,
                recommendation=(
                    f"Normalize metadata['{key}'] to '{type_name}' across "
                    "retrieved chunks."
                ),
            )
        )

    return findings, issue_count
