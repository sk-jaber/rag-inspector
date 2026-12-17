"""Relevance analyzer for normalized chunks."""

import re
from typing import Literal

from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for lightweight relevance scoring."""
    return set(re.findall(r"\w+", text.lower()))


def _compute_relevance_score(chunk: NormalizedChunk, query_tokens: set[str]) -> float:
    """Compute a relevance score in [0.0, 1.0] for a single chunk."""
    metadata = chunk.metadata or {}

    if "relevance_score" in metadata and isinstance(
        metadata["relevance_score"], (int, float)
    ):
        if not isinstance(metadata["relevance_score"], bool):
            return max(0.0, min(1.0, float(metadata["relevance_score"])))

    chunk_tokens = _tokenize(chunk.page_content)
    if not chunk_tokens or not query_tokens:
        return 0.0

    overlap = len(query_tokens & chunk_tokens)
    return overlap / len(query_tokens)


def analyze_relevance(
    chunks: list[NormalizedChunk],
    config: InspectorConfig,
) -> tuple[list[DiagnosticFinding], int]:
    """Inspect chunks in a single pass for low or missing relevance.

    Returns a tuple of (findings, low_relevance_count).
    """
    if not chunks:
        return [], 0

    threshold = float(config.relevance_threshold)
    query_text = str(getattr(config, "query", "") or "")
    query_tokens = _tokenize(query_text)

    low_relevance_indices: list[int] = []
    empty_indices: list[int] = []

    for chunk in chunks:
        if not chunk.page_content or not chunk.page_content.strip():
            empty_indices.append(chunk.index)
            low_relevance_indices.append(chunk.index)
            continue

        score = _compute_relevance_score(chunk, query_tokens)
        if score < threshold:
            low_relevance_indices.append(chunk.index)

    findings: list[DiagnosticFinding] = []
    if low_relevance_indices:
        severity: Literal["low", "medium", "high"] = (
            "high" if len(low_relevance_indices) == len(chunks) else "medium"
        )
        findings.append(
            DiagnosticFinding(
                category="relevance",
                severity=severity,
                message=(
                    f"Detected {len(low_relevance_indices)} low-relevance chunk(s) "
                    f"below threshold {threshold:.2f}."
                ),
                document_indices=low_relevance_indices,
                recommendation=(
                    "Refine retrieval query, adjust top_k/similarity threshold, "
                    "or improve chunking to surface more relevant context."
                ),
            )
        )

    return findings, len(low_relevance_indices)
