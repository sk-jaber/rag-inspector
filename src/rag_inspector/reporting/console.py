"""Console report formatter for RAG Inspector diagnostics."""

from rag_inspector.models.report import DiagnosticReport


def format_console_report(
    report: DiagnosticReport,
    *,
    show_recommendations: bool = True,
) -> str:
    """Render a human-readable diagnostic report for terminal output."""
    lines: list[str] = [report.summary]

    if report.query:
        lines.append(f"Query: {report.query}")

    if not report.findings:
        lines.append("Findings: None (all checks passed).")
        return "\n".join(lines)

    lines.append("")
    lines.append("--- Detailed Findings ---")

    for idx, finding in enumerate(report.findings, start=1):
        severity = finding.severity.upper()
        lines.append(f"{idx}. [{severity}] ({finding.category}) {finding.message}")
        if finding.document_indices:
            lines.append(f"   Chunks: {finding.document_indices}")
        if show_recommendations and finding.recommendation:
            lines.append(f"   Action: {finding.recommendation}")

    return "\n".join(lines)


def print_console_report(
    report: DiagnosticReport,
    *,
    show_recommendations: bool = True,
) -> None:
    """Print a formatted diagnostic report to standard output."""
    print(format_console_report(report, show_recommendations=show_recommendations))
