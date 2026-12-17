"""Source diversity analyzer for normalized chunks."""

from collections import Counter
from typing import Literal

from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding


def analyze_diversity(
    chunks: list[NormalizedChunk],
    config: InspectorConfig,
) -> tuple[list[DiagnosticFinding], int]:
    """Inspect chunks in a single pass for low source diversity.

    Returns a tuple of (findings, dominant_source_count).
    """
    if not chunks:
        return [], 0

    threshold = float(config.diversity_threshold)
    source_counts: Counter[str] = Counter()
    source_indices: dict[str, list[int]] = {}

    for chunk in chunks:
        metadata = chunk.metadata or {}
        raw_source = metadata.get("source")
        source = (
            str(raw_source).strip()
            if raw_source is not None and str(raw_source).strip()
            else "unknown"
        )
        source_counts[source] += 1
        source_indices.setdefault(source, []).append(chunk.index)

    total_chunks = len(chunks)
    unique_sources = len(source_counts)
    diversity_ratio = unique_sources / total_chunks

    findings: list[DiagnosticFinding] = []
    if diversity_ratio < threshold:
        dominant_source, dominant_count = source_counts.most_common(1)[0]
        severity: Literal["low", "medium", "high"] = (
            "high" if unique_sources == 1 and total_chunks > 1 else "medium"
        )
        findings.append(
            DiagnosticFinding(
                category="diversity",
                severity=severity,
                message=(
                    f"Low source diversity ({unique_sources}/{total_chunks} unique source(s), "
                    f"ratio {diversity_ratio:.2f} below threshold {threshold:.2f}). "
                    f"Dominant source '{dominant_source}' accounts for {dominant_count} chunk(s)."
                ),
                document_indices=source_indices[dominant_source],
                recommendation=(
                    "Enable MMR/diversity reranking or cap maximum chunks per source "
                    "to avoid over-representing a single document."
                ),
            )
        )
        return findings, dominant_count

    return findings, 0
