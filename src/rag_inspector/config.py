"""Configuration models for RAG Inspector"""

from pydantic import BaseModel, Field


class InspectorConfig(BaseModel):
    """Configuration options and thresholds."""

    duplicate_detection: bool = True
    metadata_validation: bool = True
    relevance_analysis: bool = True
    diversity_analysis: bool = True
    conflict_detection: bool = False

    duplicate_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    relevance_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    diversity_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    required_metadata: list[str] = Field(default_factory=lambda: ["source"])
    metadata_types: dict[str, type] = Field(default_factory=dict)
