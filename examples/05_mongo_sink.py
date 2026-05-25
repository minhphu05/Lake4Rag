# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""05 - Real OpenAI embedder + MongoDB Atlas Vector Search sink.

Prerequisites:
  pip install "lake4rag[openai,mongodb]"
  export OPENAI_API_KEY=...
  export MONGO_URI="mongodb+srv://user:pwd@cluster.mongodb.net"
  # In Atlas, create a Vector Search index named `vector_index`
  # on `<db>.<collection>` with field `embedding`, dimensions 1536, metric cosine.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from lake4rag import RAGPipeline
from lake4rag.embedder import OpenAIEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import MongoVectorSink


def main() -> None:
    for required in ("OPENAI_API_KEY", "MONGO_URI"):
        if required not in os.environ:
            raise SystemExit(f"Please set {required} before running this example.")

    work = Path(tempfile.mkdtemp(prefix="lake4rag-mongo-"))
    notes = work / "notes"
    notes.mkdir()
    (notes / "intro.md").write_text(
        "# Lake4Rag overview\n"
        "Lake4Rag is the Compute Engine; your Atlas cluster is the Materialised View.\n" * 3,
        encoding="utf-8",
    )

    sink = MongoVectorSink(
        connection_string=os.environ["MONGO_URI"],
        database="lake4rag_demo",
        collection="chunks",
        index_name="vector_index",
    )

    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
        .with_embedder(OpenAIEmbedder(model="text-embedding-3-small"))
        .with_sink(sink)
    )

    print(pipeline.run_incremental_sync(source=str(notes)))

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
