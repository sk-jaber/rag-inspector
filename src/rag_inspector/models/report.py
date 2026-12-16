"""Unified diagnostic report schema."""

from typing import Any

from pydantic import BaseModel, Field

from rag_inspector.models.finding import DiagnosticFinding


class DiagnosticReport(BaseModel):
    """Unified output returned by RAGInspector."""

    query: str | None = None
    total_documents: int
    valid_documents: int
    duplicate_count: int = 0
    metadata_issues: int = 0
    relevance_score: float | None = None
    diversity_score: float | None = None
    conflicts_detected: int = 0
    findings: list[DiagnosticFinding] = Field(default_factory=list)

    @property
    def summary(self) -> str:
        """Human-readable one-block summary of the inspection."""
        lines = [
            "=== RAG Inspector Diagnostic Report ===",
            f"Total chunks: {self.total_documents} | Valid chunks: {self.valid_documents}",
            f"Duplicates: {self.duplicate_count} | Metadata issues: {self.metadata_issues}",
        ]
        if self.relevance_score is not None:
            lines.append(f"Relevance estimate: {self.relevance_score:.2f}")
        if self.diversity_score is not None:
            lines.append(f"Diversity score: {self.diversity_score:.2f}")
        if self.conflicts_detected:
            lines.append(
                f"Potential conflicts (experimental): {self.conflicts_detected}"
            )
        lines.append(f"Total findings: {len(self.findings)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a Python dictionary."""
        return self.model_dump()

    def to_json(self, indent: int = 2) -> str:
        """Serialize the report to a formatted JSON string."""
        return self.model_dump_json(indent=indent)
