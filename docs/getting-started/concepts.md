# Core concepts

A short tour of the ideas Lake4Rag is built on.

## 1. Compute / storage separation

Lake4Rag is a **compute engine**. It never owns your bytes. You point it at any object-store URI and it materialises Bronze / Silver / Gold tables there.

| URI scheme | Backend |
|---|---|
| `file:///...` | Local disk (great for dev). |
| `s3://...` | Amazon S3 (and S3-compatible: MinIO, Wasabi, etc.). |
| `abfss://...` | Azure Data Lake Storage Gen2. |
| `gs://...` | Google Cloud Storage. |

You can move from laptop to ADLS by changing one string. The framework code is identical.

## 2. Open Table Format (Delta Lake)

We default to **Delta Lake** via `delta-rs`. That gives us, on top of plain Parquet:

- **ACID transactions** even on object stores.
- `MERGE INTO` for cheap upserts (the foundation of incremental sync).
- **Time-travel** -- query the corpus as of yesterday, last week, before a critical change.
- **Change Data Feed** -- the per-row diff stream that Lake4Rag's Syncer consumes.

No JVM, no Spark cluster, no ZooKeeper. Pure Rust under the hood, called from Python.

## 3. The Medallion Architecture

```
Bronze ------------> Silver ------------> Gold ------------> Sinks
(raw documents)     (cleaned chunks)     (chunks + embed)   (vector DB)
```

| Layer | Row grain | Why |
|---|---|---|
| **Bronze** | one document | "what did we ingest?" -- the audit trail. |
| **Silver** | one chunk | "what should we embed?" -- the unit of retrieval. |
| **Gold** | one embedded chunk | "what should the vector DB have?" -- the source of truth for sinks. |

Every layer is an honest Delta table. You can query them with DuckDB, Polars, Spark, Trino, BigQuery -- whatever your team uses.

## 4. Stateful RAG (incremental sync)

A normal Lake4Rag sync looks like this:

```
1. Discover input files.
2. Hash each file's content; compare to existing Bronze.
3. MERGE only new / changed docs into Bronze.
4. Re-chunk only those changed Bronze rows into Silver.
5. Embed only Silver chunks not yet in Gold.
6. Read Gold's Change Data Feed since last sync.
7. Upsert / delete the corresponding rows in each downstream sink.
```

Result: re-running the pipeline on an unchanged corpus is a near-no-op. Adding one file does one embedding call, not ten thousand.

## 5. BYOP -- Bring Your Own Parser

Parsing PDFs / DOCX / scanned invoices is a swamp. Lake4Rag refuses to drown in it.

Subclass `BaseParser`, return a 3-column DataFrame (`doc_id`, `raw_text`, `metadata`), plug it in. The framework asks nothing more.

```python
from lake4rag.parsers import BaseParser
import polars as pl

class MyParser(BaseParser):
    name = "my_parser"
    def parse(self, file_path):
        text = ...  # use any library you want
        return pl.DataFrame(
            {"doc_id": [file_path], "raw_text": [text], "metadata": [self._encode_meta({})]},
            schema=self.OUTPUT_SCHEMA,
        )

pipeline.with_parser(MyParser())
```

That is the entire contract. See the [BYOP guide](../guides/custom-parser.md) for a worked example.

## 6. Pluggable sinks

The Gold table is the **Source of Truth**. Sinks are interchangeable views of it. Want to migrate from MongoDB to pgvector? Configure the new sink, run sync, done -- no re-embedding required.

You can also subscribe **multiple** sinks to the same Gold table. Each one has its own checkpoint, so they progress independently.

## 7. No JVM, no Spark, no surprises

Everything ships as a regular Python wheel and runs happily on:

- Your laptop.
- A 2 GB cloud VM.
- A Lambda / Cloud Function (cold-start friendly).
- A Databricks notebook.
- A Kubernetes cron job.

Lake4Rag deliberately avoids dependencies that would tie it to a specific runtime.
