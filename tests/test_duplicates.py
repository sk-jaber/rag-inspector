"""Tests for duplicates analyzer."""

from rag_inspector.analyzers.duplicates import analyze_duplicates
from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk


def test_duplicates_empty_chunks() -> None:
    """Empty chunk list should return no findings and zero pairs."""
    findings, pair_count = analyze_duplicates([], InspectorConfig())
    assert findings == []
    assert pair_count == 0


def test_duplicates_detects_identical_chunks() -> None:
    """Identical or near-identical chunks should be flagged as duplicates."""
    text = "Retrieval-augmented generation grounds responses in retrieved context."
    chunks = [
        NormalizedChunk(index=0, page_content=text, metadata={"source": "a.md"}),
        NormalizedChunk(index=1, page_content=text, metadata={"source": "b.md"}),
    ]
    findings, pair_count = analyze_duplicates(chunks, InspectorConfig())
    assert pair_count >= 1
    assert len(findings) >= 1
    assert findings[0].category == "duplicates"


def test_duplicates_distinct_chunks_clean() -> None:
    """Distinct chunks should not trigger duplicate findings."""
    chunks = [
        NormalizedChunk(
            index=0,
            page_content="Vector indexing speeds up similarity search.",
            metadata={"source": "a.md"},
        ),
        NormalizedChunk(
            index=1,
            page_content="PostgreSQL handles transactional relational tables.",
            metadata={"source": "b.md"},
        ),
    ]
    findings, pair_count = analyze_duplicates(chunks, InspectorConfig())
    assert pair_count == 0
    assert findings == []
