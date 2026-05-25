# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""06 - Self-hosted Qdrant + HashEmbedder.

Prerequisites:
  pip install "lake4rag[qdrant]"
  docker run -d --name qdrant --rm -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest

Then:
  python examples/06_qdrant_sink.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from lake4rag import RAGPipeline
from lake4rag.embedder import HashEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import QdrantSink


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-qdrant-"))
    notes = work / "notes"
    notes.mkdir()
    (notes / "rag_basics.md").write_text(
        "RAG combines a retriever with a generator. The retriever finds relevant chunks; "
        "the generator (an LLM) writes the final answer using those chunks.\n" * 3,
        encoding="utf-8",
    )

    sink = QdrantSink(
        url="http://localhost:6333",
        collection="lake4rag_demo",
        distance="Cosine",
    )

    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=16))
        .with_embedder(HashEmbedder(dim=128))
        .with_sink(sink)
    )

    print(pipeline.run_incremental_sync(source=str(notes)))

    [q] = HashEmbedder(dim=128).embed_batch(["explain retrieval-augmented generation"])
    print(sink.search(q, k=3))

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
