# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""``lake4rag`` command-line entry point.

Currently exposes a single subcommand:

* ``lake4rag run --config pipeline.yaml`` -- load a YAML config and
  run :meth:`RAGPipeline.run_incremental_sync`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lake4rag._version import __version__
from lake4rag.config import PipelineConfig
from lake4rag.pipeline import RAGPipeline
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lake4rag",
        description="Lake4Rag: high-performance RAG data pipeline framework.",
    )
    parser.add_argument("--version", action="version", version=f"lake4rag {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a pipeline from a YAML config.")
    run.add_argument(
        "--config",
        "-c",
        required=True,
        type=Path,
        help="Path to the pipeline YAML file.",
    )
    run.add_argument(
        "--source",
        "-s",
        default=None,
        help="Override the ingestor source URI / path.",
    )

    info = sub.add_parser("info", help="Print Lake4Rag version & extras availability.")
    info.add_argument("--check", action="store_true", help="Exit non-zero on missing extras.")

    return parser


def cmd_run(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_yaml(args.config)
    pipe = RAGPipeline.from_config(cfg)
    source = args.source or cfg.ingestor.source
    if source is None:
        logger.error("No source provided. Use --source or set ingestor.source in YAML.")
        return 2
    report = pipe.run_incremental_sync(source=source)
    print(report)
    return 0 if not report.errors else 1


def cmd_info(args: argparse.Namespace) -> int:
    from importlib import import_module

    print(f"lake4rag {__version__}")
    print()
    extras = {
        "pdf (PyMuPDF)": "fitz",
        "tokenizers (tiktoken)": "tiktoken",
        "voyage": "voyageai",
        "openai": "openai",
        "pgvector": "psycopg",
        "mongodb": "pymongo",
        "qdrant": "qdrant_client",
        "milvus": "pymilvus",
        "pinecone": "pinecone",
        "azure (storage)": "azure.storage.blob",
        "aws (s3)": "boto3",
        "gcs": "google.cloud.storage",
    }
    missing = []
    for label, module in extras.items():
        try:
            import_module(module)
            mark = "[ok]"
        except ImportError:
            mark = "[--]"
            missing.append(label)
        print(f"  {mark}  {label}")

    if args.check and missing:
        print(f"\nMissing optional extras: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "info":
        return cmd_info(args)
    parser.error(f"Unknown command: {args.command!r}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
