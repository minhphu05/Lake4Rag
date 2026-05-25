# Compute / Storage separation

> *"In the lakehouse, separation of compute and storage is the supreme principle."*

Lake4Rag is a **compute engine**. It does not own your storage layer.

## What it means in practice

| Concern | Owner |
|---|---|
| Where the bytes live (S3 bucket, ADLS account, etc.) | **You** |
| The bytes themselves | **You** (Lake4Rag never copies them anywhere private) |
| Bronze / Silver / Gold table layout | Lake4Rag |
| When and how to re-process | Lake4Rag |
| Credentials / access policies | **You** (passed via `storage_options`) |

If you delete the Lake4Rag library tomorrow, your tables remain valid Delta tables that any other reader (Spark, Trino, DuckDB, Polars, ...) can query.

## Supported physical storage

```python
storage = DeltaLakeStorage(
    base_uri="abfss://rag-lakehouse@datalake.dfs.core.windows.net/",
    storage_options={
        "azure_tenant_id":     "...",
        "azure_client_id":     "...",
        "azure_client_secret": "...",
    },
)
```

The same code works against:

| URI | Backend |
|---|---|
| `file:///tmp/lake4rag` | Local disk -- ideal for dev. |
| `s3://my-bucket/lake4rag/` | AWS S3 (or any S3-compatible store: MinIO, Wasabi, Backblaze, ...). |
| `abfss://container@account.dfs.core.windows.net/...` | Azure Data Lake Storage Gen2. |
| `gs://my-bucket/lake4rag/` | Google Cloud Storage. |

`storage_options` is forwarded verbatim to `delta-rs`. See [the delta-rs docs](https://delta-io.github.io/delta-rs/usage/loading-table/) for the full list of accepted keys per provider.

## "Write once, run anywhere"

Because Lake4Rag has no Spark / JVM dependency, the same script runs on:

- Your laptop (`pip install lake4rag` and go).
- A Lambda / Cloud Function.
- A 2 GB cloud VM.
- A Databricks notebook (where you can also `read.format("delta")` the same tables from Spark for downstream BI).
- A Kubernetes cron job inside your private network.

You can iterate locally against a `file:///` Lake, then change one line to point at production ADLS / S3. No environment surprises.

## Independence from a single vector DB

Compute / storage separation continues at the *destination* end of the pipeline. Sinks are interchangeable adapters; the Gold Delta table stays the **Source of Truth**.

```mermaid
flowchart LR
    G[(Gold)] --> PG[pgvector]
    G --> M[MongoDB]
    G --> Q[Qdrant]
    G --> MV[Milvus]
    G --> PC[Pinecone]
    G --> X[your custom sink]
```

Migration is a one-line config change followed by a single sync.

## Multi-pipeline composition

Because everything is a plain Delta table, you can layer multiple Lake4Rag pipelines:

```mermaid
flowchart LR
    Crawl[(Web crawler)] --> P1[Pipeline #1] --> Gold1[(Public Gold)]
    Internal[(Internal docs)] --> P2[Pipeline #2] --> Gold2[(Internal Gold)]
    Gold1 --> Joiner[Pipeline #3<br/>combines both]
    Gold2 --> Joiner
    Joiner --> Final[(Unified Gold)] --> Sinks
```

Each pipeline is independent, restartable, and observable -- because the storage layer is a real lakehouse, not an opaque framework cache.
