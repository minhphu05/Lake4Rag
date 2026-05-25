# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""07 - Multi-sink fan-out from a single Gold table.

Demonstrates the "Gold = Source of Truth" principle: one Lake4Rag pipeline
populates Gold once, and several sinks (here: two InMemory ones) keep
themselves in sync via independent CDF checkpoints.

In production you would mix and match real sinks, e.g. PgVectorSink for
your application + QdrantSink for analytics + InMemorySink for smoke
tests inside a notebook.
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


class NamedInMemorySink(InMemorySink):
    """Demo helper: lets each sink have a distinct `name` so checkpoints don't collide."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-fanout-"))
    notes = work / "notes"
    notes.mkdir()
    (notes / "fact1.txt").write_text("Lake4Rag uses Polars and delta-rs.\n", encoding="utf-8")
    (notes / "fact2.txt").write_text("Sinks subscribe to the Gold Delta CDF.\n", encoding="utf-8")
    (notes / "fact3.txt").write_text("There is no JVM in sight.\n", encoding="utf-8")

    sink_app = NamedInMemorySink("application")
    sink_analytics = NamedInMemorySink("analytics")

    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_embedder(HashEmbedder(dim=32))
        .with_sink(sink_app)
        .with_sink(sink_analytics)
    )

    report = pipeline.run_incremental_sync(source=str(notes))
    print(report)
    print(f"\nSink 'application' size = {len(sink_app)}")
    print(f"Sink 'analytics'   size = {len(sink_analytics)}")

    print("\nDeleting fact2.txt and re-running...")
    (notes / "fact2.txt").unlink()
    # Note: a Bronze row with no matching source file is NOT auto-deleted by
    # the FileSystemIngestor; this is intentional. See docs/architecture/stateful-rag.md.
    # Here we simulate a doc CHANGE to trigger Gold deletes via the cascade-delete path.
    (notes / "fact1.txt").write_text(
        "Lake4Rag uses Polars and delta-rs (rust-to-rust).\n", encoding="utf-8"
    )
    print(pipeline.run_incremental_sync(source=str(notes)))
    print(f"\nSink 'application' size = {len(sink_app)}")
    print(f"Sink 'analytics'   size = {len(sink_analytics)}")

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
