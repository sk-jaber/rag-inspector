"""Tests for the rag-inspector command-line interface."""

import json
from pathlib import Path

from rag_inspector.cli.main import build_parser, main


def _write_chunks_file(
    tmp_path: Path, payload: object, name: str = "chunks.json"
) -> Path:
    """Write a JSON payload to a temporary file and return its path."""
    file_path = tmp_path / name
    file_path.write_text(json.dumps(payload), encoding="utf-8")
    return file_path


def test_build_parser_parses_flags() -> None:
    """Parser should accept input path and optional diagnostic flags."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "sample.json",
            "--query",
            "What is RAG?",
            "--format",
            "json",
            "--output",
            "out.json",
            "--no-recommendations",
            "--conflicts",
            "--diversity-threshold",
            "0.4",
            "--relevance-threshold",
            "0.5",
            "--duplicate-threshold",
            "0.9",
        ]
    )

    assert args.input_file == Path("sample.json")
    assert args.query == "What is RAG?"
    assert args.format == "json"
    assert args.output == Path("out.json")
    assert args.no_recommendations is True
    assert args.conflicts is True
    assert args.diversity_threshold == 0.4
    assert args.relevance_threshold == 0.5
    assert args.duplicate_threshold == 0.9


def test_cli_console_output_and_query(tmp_path: Path, capsys: object) -> None:
    """CLI should run inspection and print a console report including the query."""
    chunks_payload = {
        "chunks": [
            {
                "index": 0,
                "page_content": "Retrieval-Augmented Generation grounds responses in retrieved context.",
                "metadata": {"source": "rag_guide.md"},
            },
            {
                "index": 1,
                "page_content": "Vector search finds semantically similar chunks before generation.",
                "metadata": {"source": "search_guide.md"},
            },
        ]
    }
    input_file = _write_chunks_file(tmp_path, chunks_payload)

    exit_code = main([str(input_file), "--query", "How does RAG ground answers?"])
    captured = capsys.readouterr()  # type: ignore[attr-defined]

    assert exit_code == 0
    assert "RAG Inspector Diagnostic Report" in captured.out
    assert "Query: How does RAG ground answers?" in captured.out


def test_cli_json_format_and_output_file(tmp_path: Path, capsys: object) -> None:
    """CLI should support --format json and write a valid JSON report to --output."""
    chunks_payload = [
        {
            "page_content": "LangGraph models stateful multi-step agent workflows.",
            "metadata": {"source": "langgraph.md"},
        }
    ]
    input_file = _write_chunks_file(tmp_path, chunks_payload)
    output_file = tmp_path / "reports" / "diagnostic.json"

    exit_code = main(
        [
            str(input_file),
            "--format",
            "json",
            "--output",
            str(output_file),
        ]
    )
    captured = capsys.readouterr()  # type: ignore[attr-defined]

    assert exit_code == 0
    stdout_data = json.loads(captured.out)
    assert stdout_data["total_documents"] == 1
    assert output_file.exists()
    assert json.loads(output_file.read_text(encoding="utf-8")) == stdout_data


def test_cli_missing_file_returns_nonzero(tmp_path: Path, capsys: object) -> None:
    """CLI should return a non-zero exit code and write to stderr on missing input."""
    missing_path = tmp_path / "does_not_exist.json"

    exit_code = main([str(missing_path)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]

    assert exit_code == 1
    assert "Error:" in captured.err


def test_cli_invalid_json_structure_returns_nonzero(
    tmp_path: Path, capsys: object
) -> None:
    """CLI should reject non-list/non-chunks JSON structures with exit code 1."""
    bad_file = _write_chunks_file(tmp_path, {"unexpected": 123}, name="bad.json")

    exit_code = main([str(bad_file)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]

    assert exit_code == 1
    assert "Error:" in captured.err
