# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""04 - Real Voyage embedder + pgvector sink.

Prerequisites:
  pip install "lake4rag[voyage,pgvector]"
  docker run -d --name pg --rm -p 5432:5432 -e POSTGRES_PASSWORD=pwd ankane/pgvector
  export VOYAGE_API_KEY=...

Then:
  python examples/04_pgvector_sink.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from lake4rag import RAGPipeline
from lake4rag.embedder import VoyageEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import PgVectorSink


def main() -> None:
    if "VOYAGE_API_KEY" not in os.environ:
        raise SystemExit("Please set VOYAGE_API_KEY before running this example.")

    work = Path(tempfile.mkdtemp(prefix="lake4rag-pg-"))
    notes = work / "notes"
    notes.mkdir()
    (notes / "intro.md").write_text(
        "# Lake4Rag\nLake4Rag turns any object store into a stateful RAG pipeline.\n" * 3,
        encoding="utf-8",
    )

    sink = PgVectorSink(
        connection_string=os.environ.get(
            "PG_CONN", "postgresql://postgres:pwd@localhost:5432/postgres"
        ),
        table="lake4rag_demo_chunks",
        distance="cosine",
    )

    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
        .with_embedder(VoyageEmbedder(model="voyage-2", batch_size=64))
        .with_sink(sink)
    )

    report = pipeline.run_incremental_sync(source=str(notes))
    print(report)
    print("\nQuerying pgvector directly:")
    [q] = VoyageEmbedder(model="voyage-2", input_type="query").embed_batch(["what is Lake4Rag?"])
    print(sink.search(q, k=3))

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
