# Core Technology Stack — Executive Summary

> **TL;DR.** Lake4Rag is built on a Rust-first, Arrow-native, JVM-free data
> stack: **Polars** for compute, **delta-rs / deltalake** for the table layer,
> **Apache Arrow / PyArrow** as the zero-copy lingua franca, the **Delta Lake
> open table format** for on-disk semantics, and the **Rust `object_store`**
> crate for cloud portability. Together they make a stateful RAG pipeline
> possible on a 2 GB laptop *and* on a 200-node cluster, with the same code.

## 1. The Five Pillars

| # | Technology       | Role in Lake4Rag                                        | Latest (May 2026) |
|---|------------------|---------------------------------------------------------|--------------------|
| 1 | **Polars**       | DataFrame engine — parsing, chunking, joins, lazy plan  | 1.40.1             |
| 2 | **delta-rs / `deltalake`** | Delta Lake reader/writer — MERGE, CDF, time travel | 1.5.1            |
| 3 | **Apache Arrow / PyArrow** | Zero-copy interchange between every layer       | 24.0.0             |
| 4 | **Delta Lake format** | The on-disk contract (transaction log + Parquet)   | spec v3 / writer v7 |
| 5 | **`object_store` (Rust)** | Multi-cloud backend abstraction                 | 0.13.2             |

Read the per-technology deep dives:

- `01-polars.md` — Polars DataFrame Library
- `02-delta-rs-deltalake.md` — delta-rs / `deltalake` Python package
- `03-apache-arrow.md` — Apache Arrow + PyArrow
- `04-delta-lake-format.md` — Delta Lake Open Table Format
- `05-storage-backends.md` — Storage Backend Options

## 2. Why Each Was Chosen

### Polars
- **Rust + Arrow + multi-threaded by default** = 20–90× faster than Pandas
  on real workloads, with a fraction of the memory.
- **Lazy optimizer + streaming engine** = the same code scales from a 2 GB
  laptop to TB-scale ingest.
- **First-class `write_delta` / `scan_delta`** = no glue code between
  compute and the lake.
- **`pl.col().str.*` namespace** = vectorized regex and string ops, the
  bread and butter of text chunking.

### `deltalake` (delta-rs)
- **No JVM, no Spark.** Single `pip install`, imports in <100 ms.
- **ACID MERGE INTO** = idempotent re-ingest, content-hash upserts.
- **Change Data Feed (CDF)** = the foundation of Lake4Rag's stateful sync.
  Re-ingestion only processes deltas, not full corpora.
- **Time travel + `restore()`** = full auditability and rollback.
- **Deletion vectors + Z-order** = cheap deletes, fast targeted reads.

### Apache Arrow / PyArrow
- **The lingua franca.** Polars, delta-rs, DuckDB, tokenizers, ONNX Runtime
  all consume/produce Arrow buffers directly.
- **Zero-copy across every stage.** A Polars DataFrame, an Arrow Table, and
  a delta-rs writer payload are the same memory.
- **PyCapsule interface** = plugin authors can return any Arrow-compatible
  object and Lake4Rag will ingest it without conversion.

### Delta Lake table format
- **The only major open table format with mature CDF in a JVM-free Python
  implementation** (2026 reality check).
- **Time travel + atomic MERGE + deletion vectors** all spec-level guarantees,
  not implementation tricks.
- **Spec is stable, governed by Linux Foundation**, supported by every major
  query engine.

### `object_store` (Rust)
- **One abstraction, every cloud.** AWS S3, Azure ADLS Gen2, Google Cloud
  Storage, MinIO, R2, local filesystem — same Python API, different URI +
  storage options.
- **Native conditional PUT** = safe concurrent writes without DynamoDB on
  most modern backends.
- **No cloud SDK code in Lake4Rag**, so the framework stays small.

## 3. Version Compatibility Matrix (May 2026)

These are the versions Lake4Rag pins by default. They are validated to work
together in CI.

| Package         | Pin       | Range we test    | Notes |
|-----------------|-----------|------------------|-------|
| Python          | 3.11      | 3.10–3.13        | 3.10 is the floor (deltalake req); 3.11 is the recommended sweet spot |
| `polars`        | 1.40.1    | `>=1.31,<2.0`    | 1.31 fixes the deltalake 1.0 `to_pyarrow` rename |
| `deltalake`     | 1.5.1     | `>=1.5,<2.0`     | 1.5 introduces `Arrow3Table` return for `get_add_actions` (breaking) |
| `pyarrow`       | 24.0.0    | `>=18,<25`       | Polars 1.40 / deltalake 1.5 both validated against PyArrow 24 |
| `pandas`        | optional  | `>=2.2`          | Only needed if your pipeline interops with Pandas-only sinks |
| `duckdb`        | 1.4.x     | `>=1.3,<2.0`     | Optional; used for SQL eval over Delta + Arrow |
| `object_store`  | bundled   | n/a              | Transitive via `delta-rs`; never pin yourself |

### Known incompatibilities to avoid
- `polars < 1.31` + `deltalake >= 1.0` → `AttributeError` in `pl.scan_delta`
  (Schema renamed `to_pyarrow` → `to_arrow`).
- `deltalake == 1.0.2` + `pl.Array(...)` columns → `write_deltalake` fails
  with field-name mismatch (`element` vs `item`). Fixed in 1.0.3+.
- `pyarrow < 14` → missing PyCapsule interface; older but still works.
- `pandas < 2.0` with `use_pyarrow_extension_array=True` → not supported.

## 4. Recommended Python Version

**Python 3.11.** Reasons:

- Floor of `deltalake` is 3.10; 3.11 adds ~10–25 % perf for hot Python loops
  in our orchestration layer.
- 3.12 still good but some scientific deps lag.
- 3.13 with free-threading (PEP 703) is **not yet** recommended for
  production Lake4Rag — Polars and delta-rs both expect GIL semantics and
  free-threaded mode triggers subtle issues at the edges.

```bash
# Recommended baseline
python3.11 -m venv .venv
source .venv/bin/activate
```

## 5. The Full Install Command

```bash
pip install \
  "polars[deltalake,pyarrow]==1.40.1" \
  "deltalake==1.5.1" \
  "pyarrow==24.0.0"
```

Or, with `uv` (recommended for speed):

```bash
uv add \
  "polars[deltalake,pyarrow]==1.40.1" \
  "deltalake==1.5.1" \
  "pyarrow==24.0.0"
```

For a minimal Lake4Rag dev environment with optional helpers:

```bash
pip install \
  "polars[deltalake,pyarrow]==1.40.1" \
  "deltalake==1.5.1" \
  "pyarrow==24.0.0" \
  "duckdb>=1.3,<2.0" \
  "fastapi>=0.115" \
  "uvicorn>=0.30" \
  "pydantic>=2.7" \
  "httpx>=0.27"
```

`uv` lockfile snippet (`pyproject.toml`):

```toml
[project]
name = "lake4rag"
version = "0.1.0"
requires-python = ">=3.11,<3.13"
dependencies = [
    "polars[deltalake,pyarrow]>=1.31,<2.0",
    "deltalake>=1.5,<2.0",
    "pyarrow>=18,<25",
]

[project.optional-dependencies]
duckdb = ["duckdb>=1.3,<2.0"]
azure = []     # no extra deps needed; delta-rs has ADLS built-in
aws = []
gcp = []
fabric = []
```

## 6. The Data Flow End-to-End

```
┌────────────────┐
│   Parser       │  pa.RecordBatchReader   (BYOP plugin)
│   (Bronze)     │ ───────────────────────►
└────────────────┘                          │
                                            ▼
                          ┌─────────────────────────────────┐
                          │  Polars LazyFrame (lazy plan)   │
                          │  - regex clean                  │
                          │  - normalize                    │
                          │  - hash chunk content           │
                          └─────────────────────────────────┘
                                            │
                                            ▼  Arrow Table (zero-copy)
                          ┌─────────────────────────────────┐
                          │  delta-rs write/merge           │
                          │  s3:// abfss:// gs://           │
                          └─────────────────────────────────┘
                                            │
                                            │  Delta Change Data Feed
                                            ▼
                          ┌─────────────────────────────────┐
                          │  CDF reader → Polars LazyFrame  │
                          │  - filter inserts + updates     │
                          │  - call embedder                │  (BYOP)
                          └─────────────────────────────────┘
                                            │
                                            ▼  Arrow Table (zero-copy)
                          ┌─────────────────────────────────┐
                          │  delta-rs MERGE into Gold       │
                          │  + deletion vectors for deletes │
                          └─────────────────────────────────┘
                                            │
                                            ▼  Arrow Table (zero-copy)
                          ┌─────────────────────────────────┐
                          │  Vector store sink              │  (BYOP)
                          │  LanceDB / Milvus / Qdrant /    │
                          │  Postgres-pgvector / FAISS file │
                          └─────────────────────────────────┘
```

Notes:
- Every arrow is a pointer pass. No serialization across the dotted
  boundaries.
- The CDF reader is the cornerstone of stateful sync — without it, every
  re-ingest would have to re-embed everything.
- BYOP = Bring Your Own Plugin (parser, embedder, sink).

## 7. Key Architectural Decisions Crystallized

| Decision                             | What it gives up        | What it gains                |
|--------------------------------------|--------------------------|------------------------------|
| Rust-first toolchain (no JVM)        | Spark-ecosystem MLlib     | 1000× faster cold start, smaller VMs |
| Delta Lake (not Iceberg, not Hudi)   | Iceberg's broader engine support | Mature CDF + JVM-free MERGE in Python |
| Polars (not Pandas/Dask)             | Pandas API familiarity    | 20–90× perf, lazy optimizer, native Arrow |
| Apache Arrow everywhere              | Some legacy NumPy idioms  | Zero-copy across every stage |
| Compute/storage separation (BYO bucket) | Catalog convenience    | True portability across clouds |
| MERGE + CDF for state (not external DB) | Need a vector store for queries | Single source of truth in Delta |
| Pluggable parsers/embedders/sinks    | Less out-of-the-box       | Users own their integration points |

## 8. Cross-cutting Gotchas

These are issues that span the stack and tend to bite first-time
contributors:

### 8.1 Type drift across the Arrow boundary
- Polars `Utf8` ↔ Arrow `large_string` (64-bit offsets). Some older code or
  Java-written Parquet files use Arrow `string` (32-bit offsets). Cast
  explicitly with `pa.compute.cast(arr, pa.large_string())` if the partition
  writer complains.
- Polars `Categorical` ↔ Arrow `dictionary<int32, utf8>`. Conversion is
  one-copy. Prefer `pl.Enum` (fixed vocabulary) when ingesting controlled
  vocabularies.
- Polars `Datetime` defaults to microsecond precision; some downstream
  systems expect milliseconds. Be explicit: `pl.col("ts").dt.cast_time_unit("ms")`.

### 8.2 Schema string-quoting subtleties in MERGE predicates
The predicate passed to `dt.merge(predicate=...)` is a SQL-like expression
string. Column names that collide with SQL keywords or contain dots must be
back-tick-quoted:

```python
predicate="t.`chunk-id` = s.`chunk-id`"
```

And string literals need double-single-quotes:

```python
predicate="t.source = 'wiki' AND t.chunk_id = s.chunk_id"
```

### 8.3 Partitioning pitfalls
- **Over-partitioning** (cardinality > ~10 000) → one tiny Parquet per
  partition → log explosion → slow reads. Don't partition on `doc_id`.
- **Under-partitioning** (cardinality < 5) → big files but no skipping.
- **Sweet spot for Lake4Rag**: `source` (10–100 values), `ingested_date`
  (one per day), or `language` (one per ISO code).
- **You cannot easily change partitioning** without rewriting the table.
  Decide carefully at design time.

### 8.4 CDF retention vs reader cursor
A consumer that lags behind the CDF retention window will silently lose
events. Always:

```python
# 30 days of retention; consumers must check in at least weekly
configuration={
    "delta.enableChangeDataFeed": "true",
    "delta.deletedFileRetentionDuration": "interval 30 days",
}
```

And consumer code should detect missing CDF and fall back to a full reseed:

```python
try:
    cdf = dt.load_cdf(starting_version=cursor).read_all()
except DeltaError as e:
    if "out of retention" in str(e).lower():
        full_reseed()
    else:
        raise
```

### 8.5 Object-store credential chains
- delta-rs **does not** read `~/.aws/credentials` automatically. Either pass
  `profile=...` in `storage_options` (1.5+) or export `AWS_*` env vars.
- ADC on GCP works automatically only if you've run
  `gcloud auth application-default login` or are on GCE.
- Azure CLI auth requires both `azure_tenant_id` and
  `azure_use_azure_cli=true` — easy to forget the tenant.

### 8.6 Path separators on Windows
- `file:///c:/path/to/table` works on Windows (note three slashes after
  `file:`). Plain `C:\path\to\table` also works for local paths.
- Forward slashes are always safer than backslashes — Polars/delta-rs
  normalize them consistently.

## 9. Troubleshooting Cheatsheet

| Symptom                                                | Probable cause                                        | Fix |
|--------------------------------------------------------|-------------------------------------------------------|-----|
| `AttributeError: 'Schema' object has no attribute 'to_pyarrow'` | Polars < 1.31 + deltalake >= 1.0 | Upgrade Polars to ≥ 1.31 |
| `CommitFailedError: concurrent transaction`            | Two writers, no locking provider                       | Enable conditional PUT (`aws_conditional_put=etag`) or DynamoDB |
| `Generic GCS error: Unsupported ApplicationCredentials type: service_account` | Wrong `service_account_key` shape | Pass JSON **string**, not parsed dict |
| `Object at location ... already exists`                | Race or stale local cache                              | Ensure unique tmp prefixes; retry |
| `Schema mismatch` on append                            | Source df has new columns                             | Pass `schema_mode="merge"` |
| `pyarrow.lib.ArrowInvalid: Schema field ... 'item' vs 'element'` | Polars Array + deltalake 1.0.2 bug | Upgrade deltalake to ≥ 1.0.3 |
| `OSError: response timed out` writing to ADLS          | Default 30s timeout too low for slow networks         | Set `storage_options["timeout"] = "120s"` |
| `Permission denied` on local fs MERGE                  | Process can't rename temp files                       | Check folder ACLs; avoid running on Dropbox/OneDrive sync folders |
| MERGE silently slow                                    | Predicate not partition-aligned                       | Include partition columns in MERGE predicate |
| Vacuum doesn't free space                              | Retention window not yet expired                      | Pass `enforce_retention_duration=False` (carefully!) |

## 10. Key Insights for the Implementation Team

1. **Pin to compatible versions.** Polars 1.40 + deltalake 1.5 + PyArrow 24
   is the validated 2026 baseline. Older deltalake breaks Polars'
   `scan_delta`; older Polars breaks on new delta-rs schema methods. Use the
   pyproject snippet in §5.
2. **CDF is the heart of stateful sync.** Every table that Lake4Rag emits
   should be created with `delta.enableChangeDataFeed=true`. Without it,
   every downstream consumer re-reads the whole table on every run. Pair it
   with a generous `delta.deletedFileRetentionDuration` (≥ 7 days, ideally
   30) so slow consumers don't fall out of the window.
3. **Deletion vectors should be on by default for Silver and Gold.**
   `delta.enableDeletionVectors=true`. They turn a 100 GB GDPR delete into
   a 100 KB bitmap write. Bronze is usually append-only so DVs are not
   required there.
4. **The handoff to plugins is Arrow, not pickle.** Plugin authors who
   return `pa.Table`, `pa.RecordBatchReader`, or any object exposing the
   PyCapsule interface get zero-copy ingestion for free. Document this
   contract prominently in the SDK and ship a `lake4rag.contracts` module
   that runtime-checks `__arrow_c_array__` / `__arrow_c_stream__`.
5. **Conditional-PUT locking is the future.** For S3-compatible backends
   (AWS S3 in modern regions, MinIO 2025+, Cloudflare R2), use
   `aws_conditional_put=etag` instead of DynamoDB. Fewer moving parts,
   identical safety, zero extra cost. Keep DynamoDB as a fallback only for
   legacy tables.

## 11. Recommended Lake4Rag Defaults

These are the table properties Lake4Rag's CLI sets when creating a new
Bronze/Silver/Gold trio. Copy-paste into your project bootstrap script.

```python
COMMON_DELTA_CONFIG = {
    "delta.enableChangeDataFeed": "true",
    "delta.dataSkippingNumIndexedCols": "8",
    "delta.checkpointInterval": "10",
    "delta.logRetentionDuration": "interval 30 days",
    "delta.deletedFileRetentionDuration": "interval 7 days",
}

BRONZE_CONFIG = {**COMMON_DELTA_CONFIG}
SILVER_CONFIG = {
    **COMMON_DELTA_CONFIG,
    "delta.enableDeletionVectors": "true",
}
GOLD_CONFIG = {
    **COMMON_DELTA_CONFIG,
    "delta.enableDeletionVectors": "true",
    "delta.deletedFileRetentionDuration": "interval 1 day",  # tighter, embeddings churn
}

WRITER_PROPERTIES = {
    "bronze": dict(compression="snappy",  target_file_size= 67_108_864),
    "silver": dict(compression="zstd",     target_file_size=134_217_728),
    "gold":   dict(compression="zstd",     target_file_size=134_217_728),
}
```

Maintenance cadence:

| Table  | `optimize.compact` | `optimize.z_order` | `vacuum`            |
|--------|--------------------|--------------------|---------------------|
| Bronze | weekly             | n/a                | weekly, 168 h        |
| Silver | daily              | weekly, on `doc_id`| weekly, 168 h        |
| Gold   | daily              | daily, on `chunk_id`| daily, 24 h         |

## 12. The Five-Sentence Pitch

Lake4Rag is a Rust-native data framework for stateful Retrieval-Augmented
Generation pipelines. It runs entirely in Python (no JVM, no Spark) by
combining the Polars DataFrame engine, the `delta-rs` Delta Lake writer,
and the Apache Arrow zero-copy memory model. Every Lake4Rag pipeline writes
to user-owned cloud storage as a Delta Lake table — making the data
auditable, time-travelable, and incrementally syncable via Change Data
Feed. Re-ingesting a corpus only embeds and indexes the rows that
*actually changed*, because CDF tells us exactly what they are. The same
pipeline scales from a 2 GB developer laptop to a Databricks-class
cluster, with the same code, on the same Delta tables.

## 9. References

This summary distills the per-file research. Full citations are listed at
the bottom of each technology file:

- `01-polars.md` — Polars docs, GitHub, 2026 benchmarks
- `02-delta-rs-deltalake.md` — delta-rs repo, 1.5 release notes, CDF/MERGE/Z-order
- `03-apache-arrow.md` — Arrow site, PyArrow 24.0.0 release, format spec
- `04-delta-lake-format.md` — Delta protocol, CDF, deletion vectors, format comparisons
- `05-storage-backends.md` — `object_store` Rust crate, per-cloud auth docs
