"""Diagnostic finding schema."""

from typing import Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["low", "medium", "high"]
FindingCategory = Literal[
    "duplicates",
    "metadata",
    "relevance",
    "diversity",
    "conflicts",
]


class DiagnosticFinding(BaseModel):
    """Represents a single actionable quality issue found during inspection."""

    category: FindingCategory
    severity: SeverityLevel
    message: str
    document_indices: list[int] | list[list[int]] = Field(default_factory=list)
    recommendation: str | None = None
