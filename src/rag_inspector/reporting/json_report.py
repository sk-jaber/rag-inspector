"""JSON report serializer and writer for RAG Inspector diagnostics."""

import json
from pathlib import Path
from typing import Any

from rag_inspector.models.report import DiagnosticReport


def format_json_report(
    report: DiagnosticReport,
    *,
    indent: int = 2,
) -> str:
    """Return a formatted JSON string representation of a DiagnosticReport."""
    return report.to_json(indent=indent)


def to_report_dict(report: DiagnosticReport) -> dict[str, Any]:
    """Return a dictionary representation of a DiagnosticReport."""
    return report.to_dict()


def write_json_report(
    report: DiagnosticReport,
    output_path: str | Path,
    *,
    indent: int = 2,
) -> Path:
    """Write a DiagnosticReport as a UTF-8 JSON file and return the path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_json_report(report, indent=indent), encoding="utf-8")
    return path
