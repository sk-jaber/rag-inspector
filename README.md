# rag-inspector

A modular, type-safe diagnostic toolkit for inspecting retrieved RAG chunks across metadata completeness, near-duplicate redundancy, relevance, source diversity, and potential conflicts.

## Features

- **Multi-Analyzer Diagnostics:** Evaluates retrieved chunks for metadata issues, near-duplicates, relevance, diversity, and (optionally) experimental conflicts through a centralized `InspectorConfig` and `RAGInspector` orchestrator.
- **Structured Reporting Layer:** Adapts `InspectionResult` objects into `DiagnosticReport` instances via `to_diagnostic_report()`, supporting console output and JSON serialization (`format_console_report`, `format_json_report`, `write_json_report`).
- **Command-Line Interface:** Provides a built-in CLI (`rag-inspector` and `python -m rag_inspector.cli.main`) for inspecting JSON chunk inputs and exporting reports.
- **LangChain & LCEL Compatibility:** Demonstrates integration with LangChain retrievers and LCEL runnable chains.

## Installation

Install from PyPI:

```bash
pip install rag-inspector
```

For local development, clone the repository and install in editable mode:

```bash
git clone https://github.com/sk-jaber/rag-inspector.git
cd rag-inspector
pip install -e ".[dev]"
```

## Quick Start

```python
from rag_inspector.config import InspectorConfig
from rag_inspector.inspector import RAGInspector
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.reporting import format_console_report, to_diagnostic_report

chunks = [
    NormalizedChunk(
        index=0,
        page_content="Retrieval-Augmented Generation grounds LLM answers in retrieved context.",
        metadata={"source": "rag_guide.md"},
    ),
    NormalizedChunk(
        index=1,
        page_content="Retrieval-Augmented Generation grounds LLM answers in retrieved context.",
        metadata={"source": "rag_guide.md"},
    ),
]

config = InspectorConfig(
    required_metadata=["source"],
    duplicate_detection=True,
    metadata_validation=True,
    relevance_analysis=True,
    diversity_analysis=True,
    conflict_detection=False,
)

inspector = RAGInspector(config)
raw_result = inspector.inspect(chunks)
report = to_diagnostic_report(raw_result, query="What is RAG?")

print(format_console_report(report))
```

## CLI Usage

Inspect chunks from a JSON file and print a console report:

```bash
rag-inspector sample_chunks.json --query "What is RAG?" --conflicts
```

Export a diagnostic report as JSON to standard output and a file:

```bash
rag-inspector sample_chunks.json --format json --output report.json
```

Run directly as a Python module:

```bash
python -m rag_inspector.cli.main sample_chunks.json
```

### Sample Input JSON (`sample_chunks.json`)

```json
{
  "chunks": [
    {
      "index": 0,
      "page_content": "Vector search retrieves relevant chunks by embedding similarity.",
      "metadata": {
        "source": "vector_search.md"
      }
    }
  ]
}
```

## Examples

Runnable integration examples are available in `examples/`:

- `examples/langchain_retriever_check.py` — Inspect documents returned by a LangChain retriever.
- `examples/lcel_rag_with_inspector.py` — Integrate `RAGInspector` inside an LCEL pipeline.

Run the examples with:

```bash
python examples/langchain_retriever_check.py
python examples/lcel_rag_with_inspector.py
```

## Development and Testing

Run formatting, linting, type checking, and unit tests:

```bash
ruff format --check .
ruff check .
mypy src tests examples
pytest
```

## Packaging and PyPI Release Checklist

1. **Verify Package Metadata:** Ensure `pyproject.toml` specifies an accurate `name`, `version`, `description`, `readme = "README.md"`, `requires-python`, `license`, `dependencies`, and `[project.scripts]`.
2. **Run Quality Checks:** Confirm `ruff`, `mypy`, and `pytest` pass with no errors.
3. **Build Source and Wheel Distributions:**
   ```bash
   python -m build
   ```
4. **Validate Archive Contents:** Verify the generated `.tar.gz` and `.whl` artifacts in `dist/` and test installation in a clean virtual environment.
5. **Publish to TestPyPI and PyPI:**
   ```bash
   python -m twine upload --repository testpypi dist/*
   python -m twine upload dist/*
   ```

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
