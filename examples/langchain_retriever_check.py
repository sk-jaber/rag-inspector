"""Example: Inspect documents returned by a LangChain retriever."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_inspector.config import InspectorConfig
from rag_inspector.inspector import RAGInspector
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.reporting import (
    format_console_report,
    to_diagnostic_report,
    write_json_report,
)

try:
    from langchain_core.documents import Document as LangChainDocument
except ImportError:  # pragma: no cover - fallback for running without langchain_core

    @dataclass
    class LangChainDocument:  # type: ignore[no-redef]
        """Minimal fallback matching langchain_core.documents.Document."""

        page_content: str
        metadata: dict[str, Any] = field(default_factory=dict)


def _sample_retriever_docs(query: str) -> list[LangChainDocument]:
    """Simulate documents returned by a retriever for demonstration."""
    _ = query
    return [
        LangChainDocument(
            page_content=(
                "LangChain Expression Language (LCEL) composes runnables with the pipe "
                "operator to build declarative retrieval and generation chains."
            ),
            metadata={"source": "lcel_guide.md", "page": 1},
        ),
        LangChainDocument(
            page_content=(
                "LangChain Expression Language (LCEL) composes runnables with the pipe "
                "operator to build declarative retrieval and generation chains."
            ),
            metadata={"source": "lcel_guide.md", "page": 1},
        ),
        LangChainDocument(
            page_content=(
                "Vector stores index dense embeddings so retrievers can fetch top-k "
                "relevant chunks by semantic similarity."
            ),
            metadata={},  # Missing 'source' metadata to trigger metadata validation
        ),
    ]


def to_normalized_chunks(docs: list[LangChainDocument]) -> list[NormalizedChunk]:
    """Convert retrieved LangChain documents into NormalizedChunk items."""
    return [
        NormalizedChunk(
            index=idx,
            page_content=doc.page_content,
            metadata=dict(doc.metadata or {}),
        )
        for idx, doc in enumerate(docs)
    ]


def main() -> None:
    """Run retriever diagnostics and print the formatted report."""
    query = "How does LCEL work with retrievers?"
    retrieved_docs = _sample_retriever_docs(query)
    chunks = to_normalized_chunks(retrieved_docs)

    config = InspectorConfig(
        duplicate_detection=True,
        metadata_validation=True,
        relevance_analysis=True,
        diversity_analysis=True,
        conflict_detection=False,
        required_metadata=["source"],
    )

    inspector = RAGInspector(config)
    raw_result = inspector.inspect(chunks)
    report = to_diagnostic_report(raw_result, query=query)

    print(format_console_report(report))
    # Optional: write_json_report(report, "examples/retriever_report.json")


if __name__ == "__main__":
    main()
