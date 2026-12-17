"""Tests for diagnostic report model and reporting formatters."""

import json
from pathlib import Path

from rag_inspector.models.finding import DiagnosticFinding
from rag_inspector.models.report import DiagnosticReport
from rag_inspector.reporting import (
    format_console_report,
    format_json_report,
    to_report_dict,
    write_json_report,
)


def _sample_report() -> DiagnosticReport:
    """Create a representative DiagnosticReport for testing."""
    finding = DiagnosticFinding(
        category="diversity",
        severity="medium",
        message="Low source diversity (1/3 unique source(s)).",
        document_indices=[0, 1, 2],
        recommendation="Enable MMR or cap chunks per source.",
    )
    return DiagnosticReport(
        query="How does retrieval work?",
        total_documents=3,
        valid_documents=3,
        duplicate_count=0,
        metadata_issues=0,
        relevance_score=0.78,
        diversity_score=0.33,
        conflicts_detected=1,
        findings=[finding],
    )


def test_report_summary_includes_metrics_and_scores() -> None:
    """DiagnosticReport.summary should format counts, optional scores, and findings."""
    report = _sample_report()
    summary = report.summary

    assert "Total chunks: 3 | Valid chunks: 3" in summary
    assert "Duplicates: 0 | Metadata issues: 0" in summary
    assert "Relevance estimate: 0.78" in summary
    assert "Diversity score: 0.33" in summary
    assert "Potential conflicts (experimental): 1" in summary
    assert "Total findings: 1" in summary


def test_format_console_report_with_no_findings() -> None:
    """Console formatter should clearly indicate when no findings exist."""
    report = DiagnosticReport(
        total_documents=2,
        valid_documents=2,
        findings=[],
    )
    rendered = format_console_report(report)

    assert "Findings: None (all checks passed)." in rendered
    assert "Query:" not in rendered


def test_format_console_report_with_findings_and_recommendations() -> None:
    """Console formatter should include query, severity, indices, and recommendation."""
    report = _sample_report()

    with_recs = format_console_report(report, show_recommendations=True)
    assert "Query: How does retrieval work?" in with_recs
    assert "[MEDIUM] (diversity) Low source diversity" in with_recs
    assert "Chunks: [0, 1, 2]" in with_recs
    assert "Action: Enable MMR or cap chunks per source." in with_recs

    without_recs = format_console_report(report, show_recommendations=False)
    assert "Action:" not in without_recs


def test_json_report_serialization_and_file_write(tmp_path: Path) -> None:
    """JSON helpers should serialize valid JSON and write UTF-8 output to disk."""
    report = _sample_report()

    raw_json = format_json_report(report, indent=2)
    parsed = json.loads(raw_json)
    assert parsed["total_documents"] == 3
    assert parsed["query"] == "How does retrieval work?"
    assert len(parsed["findings"]) == 1

    as_dict = to_report_dict(report)
    assert as_dict == parsed

    out_file = write_json_report(report, tmp_path / "nested" / "report.json")
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == parsed
