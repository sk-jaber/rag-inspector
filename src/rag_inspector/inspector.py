"""Core RAG Inspector orchestrator."""

from pydantic import BaseModel, Field

from rag_inspector.analyzers.conflicts import analyze_conflicts
from rag_inspector.analyzers.diversity import analyze_diversity
from rag_inspector.analyzers.duplicates import analyze_duplicates
from rag_inspector.analyzers.metadata import analyze_metadata
from rag_inspector.analyzers.relevance import analyze_relevance
from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.models.finding import DiagnosticFinding


class InspectionSummary(BaseModel):
    """Aggregated counts from each enabled analyzer."""

    total_chunks: int = 0
    metadata_issues: int = 0
    duplicate_pairs: int = 0
    low_relevance_chunks: int = 0
    dominant_source_chunks: int = 0
    conflict_pairs: int = 0
    total_issues: int = 0


class InspectionResult(BaseModel):
    """Complete output of a RAG diagnostic run."""

    findings: list[DiagnosticFinding] = Field(default_factory=list)
    summary: InspectionSummary = Field(default_factory=InspectionSummary)


class RAGInspector:
    """Runs configured diagnostic analyzers over normalized chunks."""

    def __init__(self, config: InspectorConfig | None = None) -> None:
        """Initialize the inspector with an optional configuration."""
        self.config = config or InspectorConfig()

    def inspect(self, chunks: list[NormalizedChunk]) -> InspectionResult:
        """Execute all enabled analyzers and aggregate findings and counts."""
        if not chunks:
            return InspectionResult(
                findings=[],
                summary=InspectionSummary(total_chunks=0, total_issues=0),
            )

        all_findings: list[DiagnosticFinding] = []

        metadata_issues = 0
        if self.config.metadata_validation:
            findings, metadata_issues = analyze_metadata(chunks, self.config)
            all_findings.extend(findings)

        duplicate_pairs = 0
        if self.config.duplicate_detection:
            findings, duplicate_pairs = analyze_duplicates(chunks, self.config)
            all_findings.extend(findings)

        low_relevance_chunks = 0
        if self.config.relevance_analysis:
            findings, low_relevance_chunks = analyze_relevance(chunks, self.config)
            all_findings.extend(findings)

        dominant_source_chunks = 0
        if self.config.diversity_analysis:
            findings, dominant_source_chunks = analyze_diversity(chunks, self.config)
            all_findings.extend(findings)

        conflict_pairs = 0
        if self.config.conflict_detection:
            findings, conflict_pairs = analyze_conflicts(chunks, self.config)
            all_findings.extend(findings)

        total_issues = (
            metadata_issues
            + duplicate_pairs
            + low_relevance_chunks
            + dominant_source_chunks
            + conflict_pairs
        )

        summary = InspectionSummary(
            total_chunks=len(chunks),
            metadata_issues=metadata_issues,
            duplicate_pairs=duplicate_pairs,
            low_relevance_chunks=low_relevance_chunks,
            dominant_source_chunks=dominant_source_chunks,
            conflict_pairs=conflict_pairs,
            total_issues=total_issues,
        )

        return InspectionResult(findings=all_findings, summary=summary)
