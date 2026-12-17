"""Tests for source diversity analyzer."""

from rag_inspector.analyzers.diversity import analyze_diversity
from rag_inspector.config import InspectorConfig
from rag_inspector.models.document import NormalizedChunk


def test_diversity_empty_chunks() -> None:
    """Empty chunks should return no findings and zero dominant count."""
    findings, dominant_count = analyze_diversity([], InspectorConfig())
    assert findings == []
    assert dominant_count == 0


def test_diversity_high_when_sources_vary() -> None:
    """Distinct sources above diversity threshold should not flag low diversity."""
    chunks = [
        NormalizedChunk(index=0, page_content="Alpha", metadata={"source": "s1.md"}),
        NormalizedChunk(index=1, page_content="Beta", metadata={"source": "s2.md"}),
        NormalizedChunk(index=2, page_content="Gamma", metadata={"source": "s3.md"}),
    ]
    config = InspectorConfig(diversity_threshold=0.5)
    findings, dominant_count = analyze_diversity(chunks, config)

    assert findings == []
    assert dominant_count == 0


def test_diversity_low_flags_dominant_source_indices() -> None:
    """Dominant source exceeding threshold should produce a diversity finding."""
    chunks = [
        NormalizedChunk(index=0, page_content="One", metadata={"source": "main.pdf"}),
        NormalizedChunk(index=1, page_content="Two", metadata={"source": "main.pdf"}),
        NormalizedChunk(index=2, page_content="Three", metadata={"source": "main.pdf"}),
        NormalizedChunk(index=3, page_content="Four", metadata={"source": "other.pdf"}),
    ]
    config = InspectorConfig(diversity_threshold=0.6)
    findings, dominant_count = analyze_diversity(chunks, config)

    assert dominant_count == 3
    assert len(findings) == 1
    assert findings[0].category == "diversity"
    assert findings[0].severity == "medium"
    assert findings[0].document_indices == [0, 1, 2]
