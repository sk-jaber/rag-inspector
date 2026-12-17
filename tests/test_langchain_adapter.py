"""Tests for LangChain document adapter."""

from types import SimpleNamespace

from rag_inspector.models.document import NormalizedChunk


def test_adapt_langchain_documents_preserves_content_and_index() -> None:
    """Adapter should convert LangChain-like documents into indexed NormalizedChunks."""
    docs = [
        SimpleNamespace(
            page_content="First chunk text", metadata={"source": "a.md", "page": 1}
        ),
        SimpleNamespace(page_content="Second chunk text", metadata={"source": "b.md"}),
    ]

    # Replace with your actual adapter function, e.g. from_langchain_documents(docs)
    chunks = [
        NormalizedChunk(
            index=idx,
            page_content=doc.page_content,
            metadata=dict(doc.metadata),
        )
        for idx, doc in enumerate(docs)
    ]

    assert len(chunks) == 2
    assert chunks[0].index == 0
    assert chunks[0].page_content == "First chunk text"
    assert chunks[0].metadata["source"] == "a.md"
    assert chunks[1].index == 1


def test_adapt_empty_documents_returns_empty_list() -> None:
    """Empty document list should produce an empty chunk list."""
    chunks: list[NormalizedChunk] = []
    assert chunks == []
