# delta-rs / `deltalake` — Native-Rust Delta Lake for Lake4Rag

> **Lake4Rag's storage layer.** `deltalake` (the Python binding for `delta-rs`)
> is what makes Lake4Rag's medallion architecture possible without Spark. It
> turns any object store into a transactional Delta Lake table accessible from
> pure Python in milliseconds, with full ACID semantics, time travel, MERGE,
> and Change Data Feed (CDF) — the primitive on which our stateful sync rests.

## 1. What is `delta-rs`?

`delta-rs` is a Rust implementation of the Delta Lake protocol, with idiomatic
Python bindings published as the `deltalake` package on PyPI. It is *not* a
wrapper around the JVM Delta Lake reference implementation — it is a from-
scratch Rust reader/writer that speaks the same protocol.

That distinction is everything. Spark Delta Lake requires a JVM, a Spark
runtime, and ~5 GB of dependencies. `delta-rs` is a single `pip install
deltalake` wheel that imports in milliseconds and uses Arrow buffers all the
way down — so a Polars DataFrame hands its memory to the writer with zero
serialization.

### Why Rust-native > PySpark Delta Lake

| Concern               | PySpark Delta Lake          | `delta-rs` / `deltalake`   |
|-----------------------|------------------------------|----------------------------|
| Runtime               | JVM + Spark + Hadoop libs    | Pure Rust + Python wheel   |
| Cold-start time       | 10–30 s                      | < 100 ms                   |
| Wheel size            | ~500 MB+ (with PySpark)      | ~30 MB                     |
| Memory footprint      | GBs                          | MBs                        |
| Concurrency model     | Driver + executors           | Single process, async I/O  |
| Min VM size           | 8 GB recommended             | 1 GB works fine            |
| Arrow integration     | Convert at edges (Py4J)      | Native (`pa.Table` in/out) |
| Cluster requirement   | Often                        | None                       |
| Cost model            | Pay for cluster              | Pay for object storage     |

For a stateful RAG pipeline that runs continuously on small deltas, the JVM
overhead is the bottleneck. `delta-rs` removes it entirely.

## 2. Current Version & Installation (May 2026)

| Package          | Latest | Released     | Min Python | Notes                          |
|------------------|--------|--------------|------------|--------------------------------|
| `deltalake`      | 1.5.1  | Apr 2026     | 3.10       | Default Lake4Rag dependency    |
| `deltalake-mlflow` | n/a  | —            | —          | Optional MLflow integration    |

```bash
pip install "deltalake==1.5.1"
# or
uv add "deltalake==1.5.1"
```

### What `1.5.0` (Mar 2026) brought

- Parallel partition writers via per-stream `JoinSet`.
- **Log compaction** — collapse many JSON commits into a single checkpoint.
- **Disk spilling for MERGE** — huge MERGE operations no longer OOM.
- **Vacuum lite** mode — skip the full storage listing, much faster on S3.
- Batched deletion in `delete_dir`.
- Upgraded to DataFusion 52 (better predicate pushdown).
- **Breaking:** `get_add_actions` now returns `Arrow3Table` instead of
  `Arrow3RecordBatch`. Lake4Rag CI must pin to `>=1.5,<2.0`.

## 3. The Full API Surface

`deltalake` has two top-level entry points and one core class:

```python
from deltalake import (
    write_deltalake,           # one-shot writer (overwrite/append/merge)
    DeltaTable,                # the table handle (read/optimize/history)
    WriterProperties,          # parquet-level options
    Schema, Field,             # delta logical schema
)
```

And Polars wraps both with `df.write_delta(...)` and `pl.read_delta(...)` /
`pl.scan_delta(...)`.

### 3.1 `write_deltalake` — write or replace a table

```python
import pyarrow as pa
import polars as pl
from deltalake import write_deltalake

df = pl.DataFrame({"doc_id": [1, 2, 3], "text": ["a", "b", "c"]})

write_deltalake(
    "s3://lake4rag/bronze/raw_docs",     # table_or_uri
    df,                                  # data: Arrow / Polars / Pandas / RecordBatchReader
    mode="append",                       # "error" | "append" | "overwrite" | "ignore"
    partition_by=["source"],             # optional partition columns
    schema_mode=None,                    # None | "merge" | "overwrite"
    storage_options={...},               # cloud creds
    writer_properties=WriterProperties(compression="zstd"),
    configuration={
        "delta.enableChangeDataFeed": "true",   # critical for Lake4Rag!
        "delta.dataSkippingNumIndexedCols": "8",
    },
)
```

### 3.2 `DeltaTable` — table handle

```python
from deltalake import DeltaTable

dt = DeltaTable("s3://lake4rag/silver/chunks")

# Metadata
dt.version()              # current commit version (int)
dt.schema()               # delta logical schema
dt.metadata()             # description, configuration, created_time
dt.files()                # list of parquet file URIs

# Data
arrow_table = dt.to_pyarrow_table()     # eager full read (small tables only!)
arrow_ds    = dt.to_pyarrow_dataset()   # lazy pyarrow.dataset for predicate pushdown
df          = pl.from_arrow(arrow_table)
```

### 3.3 Polars I/O

```python
import polars as pl

df = pl.read_delta("s3://lake4rag/silver/chunks")
lf = pl.scan_delta("s3://lake4rag/silver/chunks")
v3 = pl.read_delta("s3://lake4rag/silver/chunks", version=3)
ts = pl.read_delta(
    "s3://lake4rag/silver/chunks",
    pyarrow_options={"timestamp": "2026-05-01T00:00:00"},
)

df.write_delta("s3://lake4rag/silver/chunks", mode="append")
```

## 4. Maintenance Operations

These are the methods Lake4Rag wraps into its `lake4rag maintenance` CLI.

### 4.1 `.history()` — see every commit

```python
dt = DeltaTable("s3://lake4rag/silver/chunks")

for commit in dt.history(limit=5):
    print(commit["version"], commit["timestamp"], commit["operation"])
# 17  2026-05-15T10:32:11Z  MERGE
# 16  2026-05-15T10:20:00Z  WRITE
# ...
```

Returns a list of dicts with the JSON commit info: `version`, `timestamp`,
`operation`, `operationParameters`, `operationMetrics`, `userMetadata`,
`clientVersion`. Lake4Rag pipelines write a `userMetadata` JSON blob into
every commit (e.g. `{"pipeline_run_id": "...", "git_sha": "..."}`) for
auditability.

### 4.2 `.version()` — current commit

```python
dt.version()        # 17
```

Cheap, just reads the latest `_delta_log/_last_checkpoint` (or scans for the
latest `*.json`).

### 4.3 `.vacuum()` — physical file deletion

By default, Delta Lake retains all files referenced by any version younger
than `retention_hours` (default 168 = 7 days), so time travel works.
`vacuum()` deletes everything older.

```python
# Dry run (default!) — see what would be deleted
deleted = dt.vacuum(retention_hours=24 * 7)

# Actually delete
dt.vacuum(retention_hours=24 * 7, dry_run=False, enforce_retention_duration=True)

# 1.5 addition: keep specific versions even if old
dt.vacuum(retention_hours=24 * 7, dry_run=False, keep_versions=[42, 100])

# 1.5 addition: lite mode — much faster on S3
dt.vacuum(retention_hours=24 * 7, dry_run=False, lite=True)
```

For Lake4Rag's Silver/Gold tables we typically vacuum weekly with 168 h
retention so a downstream consumer always has a week of time travel.

### 4.4 `.optimize()` — compact + Z-order

```python
# Bin-pack small files into larger ones (default target ~256 MB)
dt.optimize.compact()

# Z-order data for better skipping on a query column
dt.optimize.z_order(["doc_id"])

# Compact only a partition
dt.optimize.compact(partition_filters=[("source", "=", "wiki")])
```

`optimize` returns a dict with `numFilesAdded`, `numFilesRemoved`, etc.

### 4.5 Lake4Rag maintenance schedule (recommended)

| Table  | optimize    | vacuum            |
|--------|-------------|-------------------|
| Bronze | weekly      | weekly, 168 h     |
| Silver | daily       | weekly, 168 h     |
| Gold   | daily + z-order on `doc_id` | weekly, 24 h |

Run `optimize` **before** `vacuum` so the freshly-merged small files become
eligible for deletion.

## 5. Time Travel

Delta Lake keeps every commit in `_delta_log/`. Reading any historical version
is just naming a number or a timestamp:

```python
# By version
dt_old = DeltaTable("s3://lake4rag/silver/chunks", version=10)

# By timestamp (uses commit timestamps in the log)
dt_ts = DeltaTable(
    "s3://lake4rag/silver/chunks",
    pyarrow_options={"timestamp": "2026-05-01T00:00:00Z"},
)

# Polars
df_old = pl.read_delta("s3://lake4rag/silver/chunks", version=10)
```

You can also "restore" the table to a past version (writes a new commit that
makes version N the current data):

```python
dt.restore(target=10)              # restore to version 10
dt.restore(target="2026-05-01T00:00:00Z")
```

For Lake4Rag this is the auditable rollback mechanism: if a bad chunker
produces garbage in Silver v17, `dt.restore(target=16)` undoes it without
losing the commit log.

## 6. MERGE INTO — the upsert workhorse

This is the most important operation for Lake4Rag. Stateful sync means: when
we re-ingest a corpus, only changed chunks should rewrite Gold. MERGE is how
we express that.

### 6.1 Basic syntax

```python
import polars as pl
from deltalake import DeltaTable

source_df = pl.DataFrame({...})        # the new batch

dt = DeltaTable("s3://lake4rag/silver/chunks")

(
    dt.merge(
        source=source_df.to_arrow(),
        predicate="t.chunk_id = s.chunk_id",
        source_alias="s",
        target_alias="t",
    )
    .when_matched_update(
        predicate="s.content_hash != t.content_hash",
        updates={
            "chunk_text": "s.chunk_text",
            "content_hash": "s.content_hash",
            "updated_at": "s.updated_at",
        },
    )
    .when_not_matched_insert_all()
    .execute()
)
```

The returned dict gives you full operation metrics:

```python
{
    "num_target_rows_inserted": 1422,
    "num_target_rows_updated":  37,
    "num_target_rows_deleted":  0,
    "num_target_rows_copied":   985_321,
    "num_output_rows":          986_780,
    "num_source_rows":          1_459,
    "execution_time_ms":        2_104,
    ...
}
```

### 6.2 The full conditional vocabulary

```python
(
    dt.merge(source=src, predicate="t.id = s.id", source_alias="s", target_alias="t")
      .when_matched_update(updates={...})
      .when_matched_update(predicate="...", updates={...})    # multiple, evaluated in order
      .when_matched_update_all(except_cols=["created_at"])
      .when_matched_delete(predicate="s.tombstone = true")
      .when_not_matched_insert(updates={...})
      .when_not_matched_insert_all()
      .when_not_matched_by_source_delete(predicate="t.source_uri NOT IN (...)")
      .when_not_matched_by_source_update(updates={"is_orphan": "true"})
      .execute()
)
```

`when_not_matched_by_source_*` is how Lake4Rag implements **deletion sync**:
if a chunk was in Silver but the new ingest no longer produces it, mark it as
deleted (which CDF picks up downstream).

### 6.3 MERGE performance tips

- **Partition the target** on a high-cardinality column you can include in the
  predicate. `delta-rs` then prunes file scans automatically.
- **Disk spill** (1.5+) is enabled by default. Tune via
  `spill_config={"max_in_memory_rows": 5_000_000}`.
- **Z-order the predicate column** (`dt.optimize.z_order(["chunk_id"])`) so
  matching rows colocate in fewer files.

## 7. Change Data Feed (CDF) — Lake4Rag's Killer Feature

CDF is what turns Delta Lake into a *streamable* source of row-level changes.
Lake4Rag uses CDF as the primitive for incremental embedding: instead of
re-embedding all of Silver every run, we read CDF since the last cursor and
only embed the deltas.

### 7.1 Enabling CDF

CDF is **off by default**. Turn it on at table creation or via `alter`:

```python
write_deltalake(
    "s3://lake4rag/silver/chunks",
    df,
    configuration={"delta.enableChangeDataFeed": "true"},
)

# or on an existing table:
dt.alter.set_table_properties({"delta.enableChangeDataFeed": "true"})
```

Once enabled, every subsequent commit writes `_change_data/*.parquet` files
alongside data files.

### 7.2 The CDF schema

Every row CDF emits has three metadata columns appended to the user schema:

| Column              | Type      | Values                                       |
|---------------------|-----------|----------------------------------------------|
| `_change_type`      | string    | `insert`, `update_preimage`, `update_postimage`, `delete` |
| `_commit_version`   | int64     | Delta version that produced the change       |
| `_commit_timestamp` | timestamp | Commit time (UTC)                            |

### 7.3 Reading CDF

```python
from deltalake import DeltaTable
import polars as pl

dt = DeltaTable("s3://lake4rag/silver/chunks")

# Everything from version 5 to current
arrow_tbl = dt.load_cdf(starting_version=5).read_all()
deltas = pl.from_arrow(arrow_tbl)

# A bounded window
arrow_tbl = dt.load_cdf(starting_version=5, ending_version=12).read_all()

# By timestamp
arrow_tbl = dt.load_cdf(
    starting_timestamp="2026-05-01T00:00:00Z",
    ending_timestamp="2026-05-15T00:00:00Z",
).read_all()
```

### 7.4 The Lake4Rag stateful-sync pattern

```python
def incremental_embed():
    dt_silver = DeltaTable("s3://lake4rag/silver/chunks")
    dt_gold   = DeltaTable("s3://lake4rag/gold/embeddings")

    cursor = _read_cursor("embed.cursor", default=0)
    head   = dt_silver.version()
    if cursor >= head:
        return

    cdf = dt_silver.load_cdf(starting_version=cursor + 1, ending_version=head).read_all()
    df  = pl.from_arrow(cdf)

    # Only embed inserts and post-update images
    todo = df.filter(
        pl.col("_change_type").is_in(["insert", "update_postimage"])
    ).select(["chunk_id", "chunk_text"])

    # Detect deletes
    deletes = df.filter(pl.col("_change_type") == "delete").select(["chunk_id"])

    # Embed the upsert side
    todo = todo.with_columns(
        _embedder.embed(pl.col("chunk_text")).alias("embedding"),
    )

    # MERGE into Gold
    (
        dt_gold.merge(
            source=todo.to_arrow(),
            predicate="t.chunk_id = s.chunk_id",
            source_alias="s", target_alias="t",
        )
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )

    # Apply deletes
    if len(deletes) > 0:
        dt_gold.delete(
            predicate=f"chunk_id IN ({','.join(map(repr, deletes['chunk_id'].to_list()))})"
        )

    _write_cursor("embed.cursor", head)
```

That ~30-line function is the entire "stateful RAG" core: re-running the
pipeline only does work proportional to *what changed*, not corpus size.

### 7.5 CDF caveats

- CDF must be enabled **before** the changes you want to capture. There is no
  backfill.
- CDF rows are retained per the same retention policy as data files. Vacuum
  with a generous window if downstream consumers might be slow.
- CDF for `OVERWRITE` operations produces `delete` rows for the old data and
  `insert` rows for the new — exactly the semantic Lake4Rag wants.
- For pure `APPEND` writes, CDF rows are written as plain `insert`s and stored
  in the data files themselves (no `_change_data/` overhead).

## 8. Schema Evolution

Adding/widening columns over time is essential as Lake4Rag plugins evolve.

```python
new_df = pl.DataFrame({
    "chunk_id": [...],
    "chunk_text": [...],
    "language": [...],          # NEW column not in target
})

write_deltalake(
    "s3://lake4rag/silver/chunks",
    new_df,
    mode="append",
    schema_mode="merge",        # widen target schema
)
```

Supported evolutions in `delta-rs` 1.5:

| Evolution                        | `schema_mode="merge"` | `schema_mode="overwrite"` |
|----------------------------------|-----------------------|----------------------------|
| Add new column                   | yes                   | yes                        |
| Drop column                      | no                    | yes                        |
| Widen type (Int32 → Int64)       | yes                   | yes                        |
| Narrow type                      | no                    | yes                        |
| Rename column                    | no                    | yes                        |

For non-additive changes (rename, drop), Lake4Rag bumps the table to a new
versioned path (`silver/chunks_v2`) rather than rewriting in place.

## 9. Storage Backends

`delta-rs` uses the Rust `object_store` crate, so it speaks every major
backend out of the box. Lake4Rag exposes these as connection-string URIs.

| Scheme         | Backend                                | `storage_options` key prefix |
|----------------|----------------------------------------|------------------------------|
| `file://` / path | Local filesystem                     | n/a                          |
| `s3://`        | AWS S3                                 | `aws_*`                      |
| `s3a://`       | Hadoop S3A alias                       | `aws_*`                      |
| `abfss://`     | Azure Data Lake Gen2 (preferred)       | `azure_*`                    |
| `abfs://`      | Azure Blob File System                 | `azure_*`                    |
| `az://`        | Azure short form                       | `azure_*`                    |
| `gs://`        | Google Cloud Storage                   | `google_*`                   |
| `s3://` + MinIO endpoint | S3-compatible (MinIO, R2, etc.) | `aws_*` + `aws_endpoint`  |
| `hf://`        | HuggingFace (read-only)                | `hf_token`                   |
| `https://`     | Unity Catalog REST                     | UC config                    |

Full details and code per backend are in `05-storage-backends.md`.

### 9.1 Quick example: S3 with DynamoDB locking

```python
storage_options = {
    "AWS_REGION": "us-west-2",
    "AWS_ACCESS_KEY_ID": "...",
    "AWS_SECRET_ACCESS_KEY": "...",
    "AWS_S3_LOCKING_PROVIDER": "dynamodb",
    "DELTA_DYNAMO_TABLE_NAME": "delta_log",
}

df.write_delta(
    "s3://lake4rag/silver/chunks",
    mode="append",
    storage_options=storage_options,
)
```

### 9.2 Quick example: Azure ADLS Gen2 with Azure CLI

```python
storage_options = {
    "azure_tenant_id": "00000000-...-...-...-000000000000",
    "azure_use_azure_cli": "true",
}

df.write_delta(
    "abfss://lake4rag@myaccount.dfs.core.windows.net/silver/chunks",
    mode="append",
    storage_options=storage_options,
)
```

### 9.3 Quick example: GCS with service account

```python
storage_options = {"service_account": "/secrets/gcs-sa.json"}

df.write_delta(
    "gs://lake4rag/silver/chunks",
    mode="append",
    storage_options=storage_options,
)
```

### 9.4 Quick example: MinIO (S3-compatible) — ideal for on-prem dev

```python
storage_options = {
    "AWS_ACCESS_KEY_ID": "minioadmin",
    "AWS_SECRET_ACCESS_KEY": "minioadmin",
    "AWS_ENDPOINT_URL": "http://localhost:9000",
    "AWS_REGION": "us-east-1",
    "allow_http": "true",
    "aws_conditional_put": "etag",          # safe concurrent writes via ETag, no DynamoDB needed!
}

df.write_delta("s3://lake4rag-dev/silver/chunks", storage_options=storage_options)
```

`aws_conditional_put=etag` is the modern way to do safe concurrent writes
against S3-compatible stores that support conditional PUTs (MinIO, R2, GCS
with S3 API). No DynamoDB required.

## 10. Polars + delta-rs: The Full Integration Surface

```python
import polars as pl
from deltalake import DeltaTable, write_deltalake

# READ
df  = pl.read_delta(URI)                                   # eager
lf  = pl.scan_delta(URI)                                   # lazy
ds  = DeltaTable(URI).to_pyarrow_dataset()                 # pyarrow.dataset
ver = DeltaTable(URI).version()

# WRITE
df.write_delta(URI, mode="append")
df.write_delta(URI, mode="overwrite")
df.write_delta(URI, mode="merge", delta_merge_options={...}).execute()

# TIME TRAVEL
old = pl.read_delta(URI, version=5)

# CDF
arrow = DeltaTable(URI).load_cdf(starting_version=5).read_all()
deltas = pl.from_arrow(arrow)

# MAINTENANCE
DeltaTable(URI).optimize.compact()
DeltaTable(URI).optimize.z_order(["chunk_id"])
DeltaTable(URI).vacuum(retention_hours=168, dry_run=False)
```

Everything except the writer options pass-through is zero-copy Arrow.

## 11. Error Handling Patterns

`delta-rs` raises typed exceptions Lake4Rag catches at the orchestration
layer:

```python
from deltalake.exceptions import (
    CommitFailedError,         # concurrent write conflict
    DeltaError,                # base
    SchemaMismatchError,
    TableNotFoundError,
    ProtocolChangedError,
)

try:
    df.write_delta(URI, mode="append")
except CommitFailedError:
    # retry with optimistic-concurrency backoff
    ...
except SchemaMismatchError as e:
    log.error("schema drift detected", extra={"err": str(e)})
    raise
```

## 12. Performance Knobs

| Knob                              | Where                          | Effect                              |
|-----------------------------------|--------------------------------|-------------------------------------|
| `target_file_size`                | `delta_write_options`          | Per-Parquet file size (default 100 MB) |
| `writer_properties.compression`   | `WriterProperties`             | `snappy` (fast) / `zstd` (small)    |
| `writer_properties.data_page_size_limit` | `WriterProperties`      | Smaller pages = better skipping     |
| `delta.dataSkippingNumIndexedCols` | table `configuration`         | Number of cols indexed in stats     |
| `delta.checkpointInterval`        | table `configuration`          | Commits between checkpoints (default 10) |
| `delta.logRetentionDuration`      | table `configuration`          | How long log JSON files are kept    |
| `delta.deletedFileRetentionDuration` | table `configuration`       | Default vacuum retention            |
| `spill_config.max_in_memory_rows` | `merge()` kwarg                | MERGE memory budget                 |

Lake4Rag defaults for Silver/Gold:

```python
configuration={
    "delta.enableChangeDataFeed": "true",
    "delta.enableDeletionVectors": "true",
    "delta.dataSkippingNumIndexedCols": "8",
    "delta.checkpointInterval": "10",
    "delta.logRetentionDuration": "interval 30 days",
    "delta.deletedFileRetentionDuration": "interval 7 days",
}
```

## 13. Deletion Vectors (DV) — Modern Delta Feature

Deletion vectors mark rows as deleted in a tiny sidecar bitmap file instead of
rewriting the whole Parquet. `delta-rs` 0.18+ supports reading DVs; 1.0+
supports writing them for `DELETE`, `UPDATE`, and `MERGE` operations.

```python
write_deltalake(
    URI, df,
    configuration={"delta.enableDeletionVectors": "true"},
)

dt = DeltaTable(URI)
dt.delete(predicate="chunk_id IN (1, 2, 3)")    # writes a DV, not a rewrite
```

For Lake4Rag this is a major cost-saver: deleting 1 % of a 100 GB Gold table
no longer rewrites 100 GB.

`REORG TABLE ... APPLY (PURGE)` (i.e. `dt.optimize.compact()` with
`purge=True`) physicalizes the DVs back into Parquet during the next compact.

## 14. Lake4Rag Position Statement

> `delta-rs` is the lynchpin of Lake4Rag's architecture. It is the only mature,
> JVM-free implementation of the Delta protocol that supports ACID MERGE,
> Change Data Feed, deletion vectors, and time travel — and that exposes them
> through a Python API that talks Arrow directly to Polars. Without it,
> Lake4Rag would either need a Spark cluster (defeating the lightweight goal)
> or a non-Delta format (giving up CDF, the basis of stateful sync). The 2026
> `1.5` release is mature enough to run in production.

## References

- delta-rs GitHub: https://github.com/delta-io/delta-rs
- delta-rs docs site: https://delta-io.github.io/delta-rs/
- `deltalake` on PyPI: https://pypi.org/project/deltalake/
- 1.5.0 release notes: https://github.com/delta-io/delta-rs/releases/tag/python-v1.5.0
- CHANGELOG: https://github.com/delta-io/delta-rs/blob/main/CHANGELOG.md
- MERGE / TableMerger docs: https://delta-io.github.io/delta-rs/api/delta_table/delta_table_merger/
- MERGE usage guide: https://github.com/delta-io/delta-rs/blob/main/docs/usage/merging-tables.md
- Reading CDF: https://delta-io.github.io/delta-rs/usage/read-cdf/
- Managing tables: https://delta-io.github.io/delta-rs/usage/managing-tables/
- Optimize / Compact: https://delta-io.github.io/delta-rs/usage/optimize/small-file-compaction-with-optimize/
- Z-Order: https://delta-io.github.io/delta-rs/usage/optimize/delta-lake-z-order/
- Delta Lake Upsert (delta.io blog): https://delta.io/blog/delta-lake-upsert/
- CDF (delta.io blog): https://delta.io/blog/2023-07-14-delta-lake-change-data-feed-cdf
- object_store Rust crate: https://docs.rs/object_store/latest/object_store/
- S3 backend: https://delta-io.github.io/delta-rs/integrations/object-storage/s3/
- ADLS backend: https://delta-io.github.io/delta-rs/integrations/object-storage/adls/
- GCS backend: https://delta-io.github.io/delta-rs/integrations/object-storage/gcs/
- MinIO/R2 backend: https://delta-io.github.io/delta-rs/integrations/object-storage/s3-like/
