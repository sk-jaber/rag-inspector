"""Reporting utilities for formatting and exporting diagnostic reports."""

from rag_inspector.reporting.adapter import to_diagnostic_report
from rag_inspector.reporting.console import format_console_report, print_console_report
from rag_inspector.reporting.json_report import (
    format_json_report,
    to_report_dict,
    write_json_report,
)

__all__ = [
    "format_console_report",
    "format_json_report",
    "print_console_report",
    "to_diagnostic_report",
    "to_report_dict",
    "write_json_report",
]
