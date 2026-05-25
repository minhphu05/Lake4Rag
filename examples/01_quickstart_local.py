# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""01 - Quickstart against a local file:// Delta Lake.

Runs entirely offline. Creates a temp folder, writes a few notes, builds a
pipeline with HashEmbedder + InMemorySink, runs it twice (showing
incremental sync), then queries the sink.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from lake4rag import RAGPipeline
from lake4rag.embedder import HashEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-demo-"))
    notes = work / "notes"
    lake = work / "lake"
    notes.mkdir(parents=True)

    (notes / "intro.md").write_text(
        "# Lake4Rag\nLake4Rag is a high-performance, stateful RAG data pipeline framework.\n",
        encoding="utf-8",
    )
    (notes / "engine.md").write_text(
        "# Rust under the hood\n"
        "Lake4Rag uses Polars and delta-rs, both written in Rust, for a true zero-copy pipeline.\n",
        encoding="utf-8",
    )

    sink = InMemorySink()
    pipeline = (
        RAGPipeline(storage_uri=f"file://{lake.as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_embedder(HashEmbedder(dim=64))
        .with_sink(sink)
    )

    print("==> First run (cold): full ingest")
    print(pipeline.run_incremental_sync(source=str(notes)))

    print("\n==> Second run (no changes): no-op")
    print(pipeline.run_incremental_sync(source=str(notes)))

    print("\n==> Add one new file")
    (notes / "license.md").write_text(
        "# License\nLake4Rag is released under the Apache License, Version 2.0.\n",
        encoding="utf-8",
    )
    print(pipeline.run_incremental_sync(source=str(notes)))

    print("\n==> Query the sink")
    [q] = HashEmbedder(dim=64).embed_batch(["what license does Lake4Rag use?"])
    hits = sink.search(q, k=3)
    print(hits)

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
