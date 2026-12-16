"""Custom exceptions for rag-inspector."""


class RAGInspectorError(Exception):
    """Base exception for all rag-inspector errors."""


class InvalidDocumentError(RAGInspectorError):
    """Raised when an input document cannot be normalized."""


class ConfigurationError(RAGInspectorError):
    """Raised when inspector configuration values are invalid."""
