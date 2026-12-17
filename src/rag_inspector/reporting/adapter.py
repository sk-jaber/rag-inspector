"""Adapter utilities to convert InspectionResult into DiagnosticReport."""

from rag_inspector.models.report import DiagnosticReport


def to_diagnostic_report(
    result: object,
    *,
    query: str | None = None,
) -> DiagnosticReport:
    """Convert an InspectionResult object into a DiagnosticReport."""
    summary = getattr(result, "summary", None)
    findings = list(getattr(result, "findings", []) or [])

    total_documents = int(
        getattr(summary, "total_chunks", getattr(result, "total_documents", 0)) or 0
    )
    valid_documents = int(
        getattr(
            summary,
            "valid_chunks",
            getattr(result, "valid_documents", max(total_documents - len(findings), 0)),
        )
        or 0
    )
    duplicate_count = int(
        getattr(summary, "duplicate_pairs", getattr(result, "duplicate_count", 0)) or 0
    )
    metadata_issues = int(
        getattr(summary, "metadata_issues", getattr(result, "metadata_issues", 0)) or 0
    )
    conflicts_detected = int(
        getattr(summary, "conflict_pairs", getattr(result, "conflicts_detected", 0))
        or 0
    )

    relevance_score = getattr(
        summary, "relevance_score", getattr(result, "relevance_score", None)
    )
    diversity_score = getattr(
        summary, "diversity_score", getattr(result, "diversity_score", None)
    )

    resolved_query = query if query is not None else getattr(result, "query", None)

    return DiagnosticReport(
        query=resolved_query,
        total_documents=total_documents,
        valid_documents=valid_documents,
        duplicate_count=duplicate_count,
        metadata_issues=metadata_issues,
        relevance_score=relevance_score,
        diversity_score=diversity_score,
        conflicts_detected=conflicts_detected,
        findings=findings,
    )
