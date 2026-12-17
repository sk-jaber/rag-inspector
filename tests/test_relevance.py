"""Tests for relevance analyzer."""

from rag_inspector.analyzers.relevance import analyze_relevance
from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk


def test_relevance_empty_chunks() -> None:
    """Empty chunks should return empty findings and zero count."""
    findings, count = analyze_relevance([], InspectorConfig())
    assert findings == []
    assert count == 0


def test_relevance_empty_page_content_flagged() -> None:
    """Whitespace or empty chunk content should be caught by relevance analyzer."""
    chunks = [
        NormalizedChunk(index=0, page_content="   ", metadata={"source": "empty.md"}),
    ]
    findings, count = analyze_relevance(chunks, InspectorConfig())
    assert count >= 1
    assert any(f.category == "relevance" for f in findings)
