"""Tests for metadata analyzer."""

from rag_inspector.analyzers.metadata import analyze_metadata
from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk


def test_metadata_empty_chunks() -> None:
    """Empty chunk input should return no findings and zero count."""
    findings, count = analyze_metadata([], InspectorConfig())
    assert findings == []
    assert count == 0


def test_metadata_valid_chunks_produce_no_issues() -> None:
    """Chunks with required metadata should pass without findings."""
    chunks = [
        NormalizedChunk(
            index=0, page_content="Valid content", metadata={"source": "docs/guide.md"}
        ),
        NormalizedChunk(
            index=1, page_content="More content", metadata={"source": "docs/api.md"}
        ),
    ]
    findings, count = analyze_metadata(chunks, InspectorConfig())
    assert count == 0
    assert findings == []


def test_metadata_missing_source_flags_issue() -> None:
    """Chunks missing source metadata should be flagged."""
    chunks = [
        NormalizedChunk(index=0, page_content="Chunk without source", metadata={}),
    ]
    findings, count = analyze_metadata(chunks, InspectorConfig())
    assert count >= 1
    assert any(f.category == "metadata" for f in findings)
