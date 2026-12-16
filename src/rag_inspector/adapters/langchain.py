"""Adapters for normalizing LangChain documents and generic inputs."""

from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document

from rag_inspector.exceptions import InvalidDocumentError
from rag_inspector.models.document import NormalizedChunk


def normalize_langchain_documents(
    documents: Iterable[Document | dict[str, Any] | str],
) -> list[NormalizedChunk]:
    """Convert LangChain Document objects (or fallback dicts/strings) into NormalizedChunks."""
    normalized: list[NormalizedChunk] = []

    for index, doc in enumerate(documents):
        if isinstance(doc, Document):
            content = doc.page_content
            metadata = dict(doc.metadata) if doc.metadata else {}
            source_type = "langchain_document"
        elif isinstance(doc, dict):
            if "page_content" not in doc:
                raise InvalidDocumentError(
                    f"Dict document at index {index} is missing required 'page_content' key."
                )
            content = str(doc["page_content"])
            raw_meta = doc.get("metadata", {})
            metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            source_type = "dict"
        elif isinstance(doc, str):
            content = doc
            metadata = {}
            source_type = "str"
        else:
            raise InvalidDocumentError(
                f"Unsupported document type at index {index}: {type(doc).__name__}"
            )

        normalized.append(
            NormalizedChunk(
                index=index,
                page_content=content,
                metadata=metadata,
                source_type=source_type,
            )
        )

    return normalized
