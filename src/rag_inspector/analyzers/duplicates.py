"""Duplicate and near-duplicate chunk analyzer"""

import re
from difflib import SequenceMatcher
from typing import Literal

from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding


def _normalize_text(text: str) -> str:
    """Normalize whitespace and casing for lightweight similarity comparison."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned


def analyze_duplicates(
    chunks: list[NormalizedChunk],
    config: InspectorConfig,
) -> tuple[list[DiagnosticFinding], int]:
    """Detect exact or near-duplicate chunk pairs based on configured threshold.

    Returns a tuple of (findings, duplicate_pair_count).
    """
    threshold: float = float(getattr(config, "duplicate_threshold", 0.95))
    duplicate_pairs: list[list[int]] = []
    exact_pairs: list[list[int]] = []

    normalized_texts = [
        (chunk.index, _normalize_text(chunk.page_content)) for chunk in chunks
    ]
    total_chunks = len(normalized_texts)
    for i in range(total_chunks):
        index_a, text_a = normalized_texts[i]
        if not text_a:
            continue
        for j in range(i + 1, total_chunks):
            index_b, text_b = normalized_texts[j]
            if not text_b:
                continue

            if text_a == text_b:
                ratio = 1.0
            else:
                ratio = SequenceMatcher(None, text_a, text_b).ratio()

            if ratio >= threshold:
                pair = [index_a, index_b]
                duplicate_pairs.append(pair)
                if ratio == 1.0:
                    exact_pairs.append(pair)

    findings: list[DiagnosticFinding] = []
    if duplicate_pairs:
        severity: Literal["low", "medium", "high"] = (
            "high" if len(exact_pairs) == len(duplicate_pairs) else "medium"
        )
        findings.append(
            DiagnosticFinding(
                category="duplicates",
                severity=severity,
                message=f"Detected {len(duplicate_pairs)} duplicate/near-duplicate chunk pair(s) at threshold {threshold:.2f}.",
                document_indices=duplicate_pairs,
                recommendation="Deduplicate retrieved chunks or increase chunking/retrieval diversity to avoid redundant context tokens.",
            )
        )

    return findings, len(duplicate_pairs)
