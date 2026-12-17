"""Potential factual conflict analyzer for normalized chunks."""

import re
from typing import Literal

from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "cannot",
        "can't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "doesn't",
        "don't",
        "didn't",
    }
)
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
        "that",
        "this",
        "it",
    }
)


def _extract_tokens(text: str) -> set[str]:
    """Extract lowercase word tokens."""
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def _has_polarity_conflict(tokens_a: set[str], tokens_b: set[str]) -> bool:
    """Detect if two chunks share significant topic tokens with opposite negation polarity."""
    neg_a = bool(tokens_a & _NEGATION_WORDS)
    neg_b = bool(tokens_b & _NEGATION_WORDS)
    if neg_a == neg_b:
        return False

    content_a = tokens_a - _NEGATION_WORDS - _STOPWORDS
    content_b = tokens_b - _NEGATION_WORDS - _STOPWORDS
    if not content_a or not content_b:
        return False

    overlap = len(content_a & content_b)
    min_len = min(len(content_a), len(content_b))
    return overlap >= 3 and (overlap / min_len) >= 0.5


def analyze_conflicts(
    chunks: list[NormalizedChunk],
    config: InspectorConfig,
) -> tuple[list[DiagnosticFinding], int]:
    """Detect potential conflicting chunk pairs using lightweight polarity checks.

    Returns a tuple of (findings, conflict_pair_count).
    """
    if not config.conflict_detection or len(chunks) < 2:
        return [], 0

    tokenized_chunks = [
        (chunk.index, _extract_tokens(chunk.page_content)) for chunk in chunks
    ]
    conflict_pairs: list[list[int]] = []

    total = len(tokenized_chunks)
    for i in range(total):
        index_a, tokens_a = tokenized_chunks[i]
        if not tokens_a:
            continue
        for j in range(i + 1, total):
            index_b, tokens_b = tokenized_chunks[j]
            if not tokens_b:
                continue

            if _has_polarity_conflict(tokens_a, tokens_b):
                conflict_pairs.append([index_a, index_b])

    findings: list[DiagnosticFinding] = []
    if conflict_pairs:
        severity: Literal["low", "medium", "high"] = (
            "high" if len(conflict_pairs) >= 2 else "medium"
        )
        findings.append(
            DiagnosticFinding(
                category="conflicts",
                severity=severity,
                message=(
                    f"Detected {len(conflict_pairs)} potentially conflicting chunk pair(s) "
                    "with overlapping content and opposite polarity."
                ),
                document_indices=conflict_pairs,
                recommendation=(
                    "Verify source timestamps or authority and resolve contradictory "
                    "statements before passing context to generation."
                ),
            )
        )

    return findings, len(conflict_pairs)
