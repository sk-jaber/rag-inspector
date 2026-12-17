"""Command-line interface for RAG Inspector."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from rag_inspector.config import InspectorConfig
from rag_inspector.inspector import RAGInspector
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.reporting import (
    format_console_report,
    format_json_report,
    to_diagnostic_report,
    write_json_report,
)


def _load_chunks_from_json(input_path: Path) -> list[NormalizedChunk]:
    """Load NormalizedChunk items from a JSON list or {'chunks': [...]} object."""
    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    items = (
        raw_data["chunks"]
        if isinstance(raw_data, dict) and "chunks" in raw_data
        else raw_data
    )

    if not isinstance(items, list):
        raise ValueError(
            "Input JSON must be a list of chunk objects or contain a 'chunks' list."
        )

    chunks: list[NormalizedChunk] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Chunk at position {idx} must be a JSON object.")

        content = item.get("page_content")
        if not isinstance(content, str):
            content = str(item.get("content", ""))

        raw_metadata = item.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
        chunk_index = int(item.get("index", idx))

        chunks.append(
            NormalizedChunk(
                index=chunk_index,
                page_content=content,
                metadata=metadata,
            )
        )

    return chunks


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the rag-inspector CLI."""
    parser = argparse.ArgumentParser(
        prog="rag-inspector",
        description="Inspect retrieved RAG chunks for metadata, duplicate, relevance, diversity, and conflict issues.",
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to a JSON file containing chunks (list of objects or {'chunks': [...]})",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional query associated with the retrieved chunks",
    )
    parser.add_argument(
        "--format",
        choices=("console", "json"),
        default="console",
        help="Output format for stdout (default: console)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write a JSON diagnostic report",
    )
    parser.add_argument(
        "--no-recommendations",
        action="store_true",
        help="Hide remediation recommendations in console output",
    )
    parser.add_argument(
        "--conflicts",
        action="store_true",
        help="Enable experimental conflict detection",
    )
    parser.add_argument(
        "--diversity-threshold",
        type=float,
        default=None,
        help="Override diversity_threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=None,
        help="Override relevance_threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=None,
        help="Override duplicate_threshold (0.0 to 1.0)",
    )
    return parser


def _build_config(args: argparse.Namespace) -> InspectorConfig:
    """Build InspectorConfig from parsed CLI arguments."""
    overrides: dict[str, object] = {}
    if args.conflicts:
        overrides["conflict_detection"] = True
    if args.diversity_threshold is not None:
        overrides["diversity_threshold"] = args.diversity_threshold
    if args.relevance_threshold is not None:
        overrides["relevance_threshold"] = args.relevance_threshold
    if args.duplicate_threshold is not None:
        overrides["duplicate_threshold"] = args.duplicate_threshold

    return InspectorConfig(**overrides)  # type: ignore[arg-type]


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the rag-inspector CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        chunks = _load_chunks_from_json(args.input_file)
        config = _build_config(args)
        inspector = RAGInspector(config)
        raw_result = inspector.inspect(chunks)
        report = to_diagnostic_report(raw_result, query=args.query)

        if args.query is not None and getattr(report, "query", None) is None:
            report = report.model_copy(update={"query": args.query})

        if args.output is not None:
            write_json_report(report, args.output)

        if args.format == "json":
            print(format_json_report(report))
        else:
            print(
                format_console_report(
                    report,
                    show_recommendations=not args.no_recommendations,
                )
            )
        return 0
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
