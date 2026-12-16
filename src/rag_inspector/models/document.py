"""Normalized internal representation of a retrieved chunk."""

from typing import Any

from pydantic import BaseModel, Field


class NormalizedChunk(BaseModel):
    """Standardized chunk representation converted from LangChain Documents or dicts."""

    index: int
    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_type: str = "unknown"
