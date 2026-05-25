# Quickstart

This page gets you from zero to a working Lake4Rag pipeline in under five minutes.

## 1. Install

```bash
pip install lake4rag
```

(The default install gives you the core engine plus the in-memory sink and hash embedder, both of which require no API keys.)

## 2. Drop a few text files in a folder

```bash
mkdir -p ./my_notes
echo "Lake4Rag is a high-performance RAG data pipeline framework." > ./my_notes/intro.txt
echo "It uses Polars + delta-rs for a Rust-to-Rust pipeline." > ./my_notes/engine.txt
```

## 3. Run a pipeline

```python
from lake4rag import RAGPipeline
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.embedder import HashEmbedder
from lake4rag.sinks import InMemorySink

sink = InMemorySink()

pipeline = (
    RAGPipeline(storage_uri="file:///tmp/lake4rag-demo")
    .with_parser(SimpleTextParser())
    .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
    .with_embedder(HashEmbedder(dim=64))
    .with_sink(sink)
)

report = pipeline.run_incremental_sync(source="./my_notes/")
print(report)

# Search through the sink that just got populated:
embedder = HashEmbedder(dim=64)
[query] = embedder.embed_batch(["what is Lake4Rag?"])
print(sink.search(query, k=2))
```

You will see output similar to:

```text
SyncReport(discovered=2, bronze_upserts=2, silver_chunks=2, embedded=2,
           sink_upserts=2, sink_deletes=0, duration=0.04s, errors=0)
```

## 4. What just happened?

Lake4Rag created the following structure on disk:

```
/tmp/lake4rag-demo/
├── bronze/
│   ├── _delta_log/
│   └── *.parquet
├── silver/
│   ├── _delta_log/
│   └── *.parquet
├── gold/
│   ├── _delta_log/
│   └── *.parquet
└── _checkpoints/
    └── sink_inmemory.json
```

- **Bronze** -- raw text + content hash for each file.
- **Silver** -- cleaned, chunked text.
- **Gold** -- chunks with embeddings (the Source of Truth).
- **`_checkpoints/`** -- per-sink watermark so the next run only processes what changed.

## 5. Make a change, run again

```bash
echo "And it ships under Apache 2.0." >> ./my_notes/intro.txt
```

```python
report = pipeline.run_incremental_sync(source="./my_notes/")
print(report)
```

```text
SyncReport(discovered=2, bronze_upserts=1, silver_chunks=1,
           embedded=1, sink_upserts=1, sink_deletes=0, ...)
```

Only the changed file was re-processed. That's incremental sync.

## Next steps

- Switch to a real embedder and sink: see [Sinks module](../modules/sinks.md) and [Embedder module](../modules/embedder.md).
- Plug in a beefier parser (docling, unstructured): see the [BYOP guide](../guides/custom-parser.md).
- Switch from local disk to the cloud: same code, just point `storage_uri` at `s3://...`, `abfss://...`, or `gs://...` and pass any needed credentials via `storage_options=...`.
