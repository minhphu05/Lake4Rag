# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""08 - Vector search **on the Delta table itself**, no external DB.

Demonstrates the killer feature: ``NativeLakeSink``. Your Gold Delta
table IS the vector store; the search engine (brute-force NumPy or
HNSW via USearch) lives inside the framework, the Shadow Index lives
next to your Parquet files in S3 / ADLS / your laptop disk.

Cost of running this script with the brute-force engine: $0.
Cost of running it on Pinecone with the same data: monthly fee + RTT.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from lake4rag import NativeLakeSink, RAGPipeline
from lake4rag.embedder import MockEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-native-"))
    notes = work / "notes"
    notes.mkdir()

    # Three policy documents, each tagged with a department in metadata.
    (notes / "hr.md").write_text(
        "# HR\n\nAnnual leave policy: 14 paid days per year.\n" * 3,
        encoding="utf-8",
    )
    (notes / "eng.md").write_text(
        "# Engineering\n\nOn-call rotation policy: 1 week per quarter.\n" * 3,
        encoding="utf-8",
    )
    (notes / "finance.md").write_text(
        "# Finance\n\nExpense reimbursement: net-30 days policy.\n" * 3,
        encoding="utf-8",
    )

    sink = NativeLakeSink(
        engine="auto",  # brute-force below 1M rows; HNSW above
        auto_hnsw_threshold=1_000_000,
        metric="cosine",
        persist_index=True,  # write Shadow Index next to Gold
    )

    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_embedder(MockEmbedder(dim=64))  # swap for Voyage / OpenAI in prod
        .with_sink(sink)
    )

    print("==> Run incremental sync (ingests + embeds + builds index)")
    print(pipeline.run_incremental_sync(source=str(notes)))

    print("\n==> Pull a real chunk text from Gold and use it as the query")
    from lake4rag.storage import StorageLayer

    gold = pipeline.storage.read(StorageLayer.GOLD)
    sample_query_text = gold["text"][0]
    print(f"   query: {sample_query_text[:60]!r}...")

    print("\n==> Top-3 unfiltered hits (the chunk itself wins by definition)")
    hits = pipeline.search(sample_query_text, top_k=3)
    for row in hits.iter_rows(named=True):
        print(f"   - score={row['score']:.4f}  doc_id={row['doc_id']}")

    print("\n==> Same query with metadata filter (only HR doc allowed)")
    hr_doc = next(d for d in gold["doc_id"].to_list() if "hr.md" in d)
    filtered = pipeline.search(sample_query_text, top_k=3, filter={"doc_id": hr_doc})
    for row in filtered.iter_rows(named=True):
        print(f"   - score={row['score']:.4f}  doc_id={row['doc_id']}")

    # Show that the Shadow Index is on disk next to Parquet files.
    index_dir = work / "lake" / "_index"
    if index_dir.exists():
        print(f"\n==> Shadow Index files written to {index_dir}:")
        for f in index_dir.iterdir():
            print(f"   - {f.name}  ({f.stat().st_size} bytes)")

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
