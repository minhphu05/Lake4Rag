<p align="center">
  <img src="assets/lake4rag-logo.png" alt="Lake4Rag" width="320"/>
</p>

<h1 align="center">Lake4Rag</h1>

<p align="center">
  <strong>High-performance, stateful RAG data pipeline framework<br/>
  leveraging Polars + delta-rs and the Medallion Architecture.</strong>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.vi.md">Tiếng Việt</a>
</p>

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/lake4rag.svg)](https://pypi.org/project/lake4rag/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/lake4rag.svg?label=PyPI%20downloads)](https://pypi.org/project/lake4rag/)
[![CI](https://github.com/lake4rag/lake4rag/actions/workflows/ci.yml/badge.svg)](https://github.com/lake4rag/lake4rag/actions/workflows/ci.yml)
[![CodeQL](https://github.com/lake4rag/lake4rag/actions/workflows/codeql.yml/badge.svg)](https://github.com/lake4rag/lake4rag/actions/workflows/codeql.yml)
[![codecov](https://codecov.io/gh/lake4rag/lake4rag/graph/badge.svg)](https://codecov.io/gh/lake4rag/lake4rag)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/lake4rag/lake4rag/badge)](https://scorecard.dev/viewer/?uri=github.com/lake4rag/lake4rag)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-blue.svg)](http://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://pre-commit.com/)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-526CFE)](https://lake4rag.github.io/lake4rag/)

Lake4Rag turns a plain object store (ADLS, S3, GCS, MinIO, or your laptop disk) into a **stateful, versioned, incremental** data pipeline for Retrieval-Augmented Generation — without dragging in Spark, the JVM, or any other heavyweight runtime.

It is deliberately **light, fast, and pluggable**: pick the parser, embedder, and vector database that fit your stack, and Lake4Rag handles the boring-but-critical parts in between (state, deduplication, change-data-capture, retries, batching).

---

## Table of contents

- [Why Lake4Rag?](#why-lake4rag)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quickstart (5 lines)](#quickstart-5-lines)
- [Core concepts](#core-concepts)
- [Module overview](#module-overview)
- [Bring Your Own Parser (BYOP)](#bring-your-own-parser-byop)
- [Supported sinks](#supported-sinks)
- [Where does my data live?](#where-does-my-data-live)
- [Configuration via YAML](#configuration-via-yaml)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why Lake4Rag?

Most "RAG frameworks" stop at *"call the embedding API and shove vectors into a database"*. That works for a 10-page demo. It collapses at enterprise scale, where:

- Documents change. Some get deleted. Some get re-crawled. You don't want to re-embed everything every night.
- You need an **audit trail**: which version of the law / contract / policy produced this answer?
- You can't afford a 30-minute Spark cluster spin-up just to ingest 200 new PDFs.
- You don't want to lock yourself into one vector database forever.

Lake4Rag treats the RAG corpus as a **versioned data product** sitting on a real lakehouse, not as a one-off ETL script.

| Property | Traditional script | Lake4Rag |
|---|---|---|
| Storage | Folder of pickles / per-doc JSON | Delta Lake tables (Bronze / Silver / Gold) |
| Engine | Pandas + Python loops | **Polars** (Rust) — vectorized, multi-threaded |
| Lakehouse runtime | Spark + JVM (~2 GB RAM, slow start) | **delta-rs** (Rust) — `pip install`, no JVM |
| State management | "Did I already embed this?" tracked in spreadsheets | **Content-hash dedup + Delta Change Data Feed** |
| Incremental sync | "Re-index everything" | Upsert / delete only what changed |
| Vector DB | Hard-coded to one vendor | **Pluggable sinks** (pgvector, Mongo, Qdrant, Milvus, Pinecone, …) |
| Parser | Hard-coded to one PDF library | **Bring Your Own Parser** (BYOP) |

---

## Architecture

Lake4Rag organizes the RAG corpus into a **Medallion Architecture** on Delta Lake.

```
                    ┌─────────────────────────────────────────────────────────────┐
                    │                    LAKE4RAG (Compute Engine)                 │
                    │                                                              │
  ┌──────────┐      │  ┌──────────┐   ┌──────────┐   ┌───────────┐                │
  │  Source  │ ───► │  │ Ingestor │──►│  Parser  │──►│ Processor │                │
  │  (web /  │      │  │ (BYOH*)  │   │ (BYOP**) │   │  Polars   │                │
  │  files)  │      │  └────┬─────┘   └────┬─────┘   │  chunker  │                │
  └──────────┘      │       │              │         └─────┬─────┘                │
                    │       ▼              ▼               ▼                       │
                    │  ┌────────┐     ┌────────┐      ┌────────┐    ┌──────────┐  │
                    │  │ BRONZE │ ──► │ SILVER │ ───► │  GOLD  │──► │  Syncer  │  │
                    │  │  (raw) │     │ (chunks)│      │(vectors)│   │   (CDF)  │  │
                    │  └────────┘     └────────┘      └────┬───┘    └────┬─────┘  │
                    │       │              │               │              │        │
                    │       └──────────────┴───────────────┘              │        │
                    │                Delta Lake (delta-rs)                │        │
                    └─────────────────────────────────────────────────────┼────────┘
                                                                          │
                       ┌──────────────────────────────────────────────────┴────┐
                       │                       Vector Sinks                     │
                       │  pgvector  •  MongoDB Atlas  •  Qdrant  •  Milvus     │
                       │              •  Pinecone  •  custom                    │
                       └────────────────────────────────────────────────────────┘

  *  BYOH  = Bring Your Own (web) Harvester / crawler
  ** BYOP  = Bring Your Own Parser (PyMuPDF, docling, Textract, …)
```

| Layer | What lives here | Schema (key columns) |
|---|---|---|
| **Bronze** | Raw documents as ingested. One row = one source file. | `doc_id`, `source_uri`, `raw_bytes` *or* `raw_text`, `content_hash`, `ingested_at`, `metadata` |
| **Silver** | Cleaned, chunked text. One row = one chunk. | `chunk_id`, `doc_id`, `chunk_index`, `text`, `token_count`, `metadata`, `processed_at` |
| **Gold** | Chunks with embeddings. **Source of Truth** for downstream sinks. | `chunk_id`, `doc_id`, `text`, `embedding` (array<float>), `model`, `embedded_at`, `metadata` |
| **Sink** | External vector DB. Kept in sync via Delta Change Data Feed. | Whatever the sink expects |

The **Gold table is the Source of Truth**. Any vector database is just a *materialized view* of Gold. Lose your Qdrant cluster? Re-create it from Gold in minutes. Want to migrate from MongoDB to pgvector? Same answer.

---

## Installation

```bash
# Core (Polars + delta-rs + the framework)
pip install lake4rag

# With a vector sink of your choice (pick one or more)
pip install "lake4rag[pgvector]"
pip install "lake4rag[mongodb]"
pip install "lake4rag[qdrant]"
pip install "lake4rag[milvus]"
pip install "lake4rag[pinecone]"

# With an embedder
pip install "lake4rag[voyage]"     # Voyage AI
pip install "lake4rag[openai]"     # OpenAI

# With a PDF parser (lightweight default)
pip install "lake4rag[pdf]"        # PyMuPDF (fitz)

# Cloud storage credential providers
pip install "lake4rag[azure]"      # ADLS Gen2
pip install "lake4rag[aws]"        # S3
pip install "lake4rag[gcs]"        # Google Cloud Storage

# Or grab everything in one go
pip install "lake4rag[all]"
```

> **No JVM. No Spark.** Everything ships as a regular Python wheel and runs happily on a 2 GB VM, on your laptop, inside a Lambda, on a Databricks notebook — anywhere CPython runs.

---

## Quickstart (5 lines)

```python
from lake4rag import RAGPipeline, PolarsProcessor, VoyageEmbedder, MongoVectorSink

pipeline = (
    RAGPipeline(storage_uri="abfss://rag-lake@myaccount.dfs.core.windows.net/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
    .with_embedder(VoyageEmbedder(model="voyage-2", batch_size=128))
    .with_sink(MongoVectorSink(connection_string="mongodb+srv://...", db="rag", collection="legal_docs"))
)
pipeline.run_incremental_sync(source="raw_crawled_data/")
```

That's it. The first run does a full ingest. Every subsequent run only processes what changed — Lake4Rag uses content hashes + Delta CDF to figure out the diff.

### Local-only quickstart (no cloud, no API)

```python
from lake4rag import RAGPipeline
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.embedder import HashEmbedder        # deterministic stub for testing
from lake4rag.sinks import InMemorySink

pipeline = (
    RAGPipeline(storage_uri="file:///tmp/lake4rag-demo")
    .with_parser(SimpleTextParser())
    .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
    .with_embedder(HashEmbedder(dim=64))
    .with_sink(InMemorySink())
)

pipeline.run_incremental_sync(source="./my_notes/")
print(pipeline.sink.search("what is medallion architecture?", k=3))
```

---

## Core concepts

### 1. Compute / storage separation

Lake4Rag is a **compute engine**. It never owns your bytes. You point it at an object store URI; it materializes Bronze / Silver / Gold tables there and walks away.

```
file:///tmp/lake4rag-demo/                  # local disk (dev)
s3://my-bucket/rag-lake/                    # AWS S3
abfss://rag@account.dfs.core.windows.net/   # Azure ADLS Gen2
gs://my-bucket/rag-lake/                    # GCP GCS
s3://minio.local:9000/rag-lake/             # MinIO (self-hosted)
```

### 2. Open table format (Delta Lake)

We default to **Delta Lake** via [`delta-rs`](https://github.com/delta-io/delta-rs). That gives us, for free:

- ACID transactions on plain object storage.
- `MERGE INTO` for cheap upserts (key for incremental sync).
- **Time-travel** — query the corpus as of yesterday, last week, before the lawyer changed clause 4.
- **Change Data Feed (CDF)** — the Syncer subscribes to "what changed in Gold?" instead of full re-scans.
- Zero JVM. Zero Spark. Pure Rust under the hood, called from Python.

### 3. Stateful RAG (incremental sync)

```
┌─────────────────────────────────────────────────────────┐
│  pipeline.run_incremental_sync()                         │
│                                                          │
│   1. Hash every input file → drop duplicates             │
│   2. MERGE new rows into Bronze                          │
│   3. Re-chunk only Bronze rows whose hash changed        │
│   4. Embed only Silver chunks not yet in Gold            │
│   5. Read Delta CDF on Gold (since last sync version)    │
│   6. Upsert new vectors / delete removed vectors in sink │
└─────────────────────────────────────────────────────────┘
```

No more "wipe the index and re-embed everything" panic. Lake4Rag knows exactly what changed.

### 4. Rust-to-Rust pipeline

```
   Polars (Rust, Arrow)  ──── zero-copy ───►  delta-rs (Rust, Arrow)  ──►  Parquet on object store
```

Both Polars and delta-rs speak Apache Arrow natively. Handing a DataFrame from one to the other is a pointer swap, not a `.to_pandas().to_csv()` round-trip. Result: **GB-scale corpora processed in seconds, not hours.**

---

## Module overview

| Module | What it does | Default implementation |
|---|---|---|
| `lake4rag.ingestor` | Pulls bytes/text into Bronze. Computes content hashes for dedup. | `FileSystemIngestor` (local & cloud URIs) |
| `lake4rag.parsers` | Turns raw bytes into a 3-column Polars DataFrame: `doc_id`, `raw_text`, `metadata`. **Pluggable (BYOP).** | `SimpleTextParser`, `FastPDFParser` (PyMuPDF) |
| `lake4rag.processors` | Vectorized cleaning + chunking. Pure Polars / Arrow — no row-by-row Python UDFs. | `PolarsProcessor` with `recursive`, `token`, `semantic` strategies |
| `lake4rag.embedder` | Batched, retried calls to embedding APIs. Async-friendly. | `VoyageEmbedder`, `OpenAIEmbedder`, `HashEmbedder` (test stub) |
| `lake4rag.sinks` | Pushes Gold rows into a vector DB via CDF-driven upsert/delete. | `PgVectorSink`, `MongoVectorSink`, `QdrantSink`, `MilvusSink`, `PineconeSink`, `InMemorySink` |
| `lake4rag.storage` | Wraps Delta Lake reads/writes for Bronze/Silver/Gold. | `DeltaLakeStorage` |
| `lake4rag.pipeline` | Orchestrates the above. | `RAGPipeline` |

---

## Parsers: one universal default + Bring Your Own (BYOP)

Real-world corpora are messy: PDFs, DOCX, PPTX, XLSX, CSV, JSON, HTML, EPUB, RTF, plus thousands of plain-text and source-code files. Lake4Rag ships **`UniversalParser`** — a single drop-in parser that handles every common format with sensible defaults and graceful degradation:

```python
from lake4rag import RAGPipeline, UniversalParser

pipeline = (
    RAGPipeline(storage_uri="s3://my-corpus/lake/")
    .with_parser(UniversalParser())   # handles .pdf, .docx, .pptx, .xlsx, .csv, .json, .html, .epub, .md, code, ...
    .with_embedder(VoyageEmbedder(model="voyage-2"))
    .with_sink(NativeLakeSink(engine="auto"))
)
```

Need OCR for scanned PDFs but the default for everything else? Override just one extension:

```python
parser = UniversalParser()
parser.register_handler(".pdf", MyOcrHandler())
pipeline.with_parser(parser)
```

Or replace the parser entirely (the BYOP escape hatch) — implement `BaseParser` from scratch:

```python
from lake4rag.parsers import BaseParser
import polars as pl

class MyDoclingParser(BaseParser):
    name = "docling"
    def parse(self, file_path: str) -> pl.DataFrame:
        # ... use docling / unstructured / Textract / your in-house OCR ...
        return pl.DataFrame({"doc_id": [...], "raw_text": [...], "metadata": [...]})
```

Lake4Rag's core ships with **no heavy ML deps**. Office / books / web handlers are an opt-in ~25 MB bundle:

```bash
pip install 'lake4rag[universal]'
```

See [`docs/modules/universal_parser.md`](docs/modules/universal_parser.md) for the full handler list and customisation patterns.

---

## Supported sinks

The Gold table is the **single source of truth**. Sinks are interchangeable views.

| Sink | Best for | Extra dep |
|---|---|---|
| **`NativeLakeSink`** :sparkles: | **Vector search directly on the Delta table -- $0 infra, zero external DB, full data residency.** Brute force engine for &lt;1M vectors, USearch HNSW for billion-scale. | (core; `pip install lake4rag[native_lake]` for HNSW) |
| **`PgVectorSink`** | ACID-strict relational stack, existing Postgres ops team, joins between vectors and business tables. | `pip install lake4rag[pgvector]` |
| **`MongoVectorSink`** | Document-shaped corpora with rich JSON metadata + Atlas Vector Search. | `pip install lake4rag[mongodb]` |
| **`QdrantSink`** | Self-hosted, payload filtering, generous free tier. | `pip install lake4rag[qdrant]` |
| **`MilvusSink`** | Huge corpora, GPU-accelerated indexes, on-prem. | `pip install lake4rag[milvus]` |
| **`PineconeSink`** | Managed SaaS, zero ops. | `pip install lake4rag[pinecone]` |
| **`InMemorySink`** | Tests, demos, notebooks. | (built-in) |

### Vector search without an external DB (`NativeLakeSink`)

Skip the $5,000/month Pinecone bill entirely. Lake4Rag's killer feature is the `NativeLakeSink`: your Gold Delta table **is** the vector store, and search runs in your Python process via NumPy SIMD (exact KNN below 1M rows) or USearch HNSW (approximate KNN at billion scale). The HNSW index is serialised back into the same bucket as a **Shadow Index** so cold starts skip the rebuild.

```python
from lake4rag import RAGPipeline, NativeLakeSink

pipeline = RAGPipeline(storage_uri="s3://my-company-data/medallion/")
pipeline.with_sink(NativeLakeSink(engine="auto"))   # brute-force or HNSW automatically

results = pipeline.search(
    query="Quy định nghỉ phép năm 2026",
    top_k=5,
    filter={"department": "HR"},        # filter on Gold metadata
)
```

See [`docs/modules/native_lake.md`](docs/modules/native_lake.md) for the full design (engines, persistence, trade-offs, when not to use it).

Need something else (Weaviate, Chroma, Vespa, OpenSearch, …)? Implement `BaseSink.upsert(rows)` / `BaseSink.delete(ids)` and you're done — see [`docs/guides/custom-sink.md`](docs/guides/custom-sink.md).

---

## Where does my data live?

Lake4Rag never copies data to a "managed" location. Your bytes stay in your bucket. The framework only writes:

```
<storage_uri>/
├── bronze/
│   ├── _delta_log/        ← Delta transaction log (state lives here)
│   └── *.parquet          ← raw documents
├── silver/
│   ├── _delta_log/
│   └── *.parquet          ← cleaned chunks
├── gold/
│   ├── _delta_log/
│   └── *.parquet          ← chunks + embeddings (Source of Truth)
└── _checkpoints/
    └── sink_<name>.json   ← last-synced Delta version per sink
```

You can `aws s3 ls` / `az storage blob list` your bucket and see exactly what Lake4Rag is doing. No magic registry. No hidden control plane.

---

## Configuration via YAML

Everything you can do in Python, you can also describe declaratively:

```yaml
# pipeline.yaml
storage:
  uri: "abfss://rag-lake@myaccount.dfs.core.windows.net/"
  format: "delta"

ingestor:
  type: "filesystem"
  source: "raw_crawled_data/"
  dedup_by: "content_hash"

parser:
  type: "fast_pdf"          # or "simple_text", or a dotted path to your custom class
  options: { ocr_fallback: false }

processor:
  type: "polars"
  chunk_size: 512
  chunk_overlap: 50
  strategy: "recursive"     # recursive | token | semantic

embedder:
  type: "voyage"
  model: "voyage-2"
  batch_size: 128
  max_retries: 5

sink:
  type: "mongodb"
  connection_string: "${MONGO_URI}"
  database: "rag"
  collection: "legal_docs"
  index_name: "vector_index"
```

```bash
lake4rag run --config pipeline.yaml
```

Environment variables (`${MONGO_URI}`) are interpolated automatically. Secrets stay out of Git.

---

## Roadmap

- [x] Medallion (Bronze / Silver / Gold) on Delta Lake via delta-rs
- [x] Polars-based vectorized chunking
- [x] BYOP / BYOC / BYOE / BYOS — pluggable parser, chunker, embedder, sink
- [x] Sinks: pgvector, MongoDB, Qdrant, Milvus, Pinecone, InMemory, **NativeLakeSink**
- [x] Embedders: Voyage, OpenAI, HashEmbedder, **EmbeddingCache** wrapper
- [x] Incremental sync via content hash + Delta Change Data Feed
- [x] Enterprise hardening: streaming batches, DLQ, auto-compaction, watermarks
- [x] Storage internals: FixedSizeList vectors, Z-Ordering, tombstone-aware CDF
- [x] **UniversalParser** + bilingual docs (English / Tiếng Việt)
- [x] LangChain-inspired: `Language.PYTHON / .GO / ...`, `HTMLHeaderChunker`, MMR search, ParentDocument retrieval
- [x] YAML & Python configuration
- [ ] Apache Iceberg backend (alongside Delta)
- [ ] Async ingestor for streaming sources (Kafka, Event Hubs)
- [ ] Built-in evaluation harness (recall@k, MRR over a labeled set)
- [ ] Web UI for browsing the Medallion (Streamlit / Gradio)

> See **[Lake4Rag vs LangChain](docs/comparison_langchain.md)** for a detailed honest side-by-side
> ([phiên bản tiếng Việt](docs/comparison_langchain.vi.md)).

---

## Contributing

We love contributions. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for:

- Local dev setup (`pip install -e ".[dev,all]"`)
- Code style (`ruff`, `mypy`)
- Test layout (`pytest -m "not integration"`)
- How to write a new `Sink` or `Parser`
- Pull-request checklist

Please also review the [Code of Conduct](CODE_OF_CONDUCT.md). All participants are expected to follow it.

---

## License

Lake4Rag is released under the [Apache License, Version 2.0](LICENSE).

The Apache 2.0 license includes an explicit **patent grant** — meaning every contributor automatically licenses any patents they hold over their contributions. That makes Lake4Rag safe to adopt in commercial / enterprise settings.

See [`NOTICE`](NOTICE) for third-party attributions.

---

<sub>**Lake4Rag** — *because your RAG corpus deserves a real lakehouse, not a pile of pickles.*</sub>
