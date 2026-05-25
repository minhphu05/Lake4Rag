# Delta Lake — The Open Table Format Underneath Lake4Rag

> **Lake4Rag's on-disk contract.** Delta Lake is the table format that turns a
> pile of Parquet files in an object store into an ACID-compliant,
> time-traveling, MERGE-able, change-feed-emitting table. It's the spec our
> Bronze / Silver / Gold layers conform to. This document covers the spec
> itself — what's actually on disk — independent of any particular
> implementation.

## 1. What is Delta Lake?

Delta Lake is an **open table format** originally created at Databricks
(2019), open-sourced under Apache 2.0, and now governed by the Linux
Foundation. It defines:

- A directory layout (`_delta_log/` next to `*.parquet` data files).
- A JSON-line transaction log that records every change.
- A protocol for readers and writers to coordinate (versioning, features,
  ACID semantics).
- Optional advanced features: Change Data Feed, Deletion Vectors, Column
  Mapping, Identity Columns, etc.

The format is implementation-agnostic. Spark, `delta-rs`, DuckDB (via
`delta_scan`), Apache Flink, Trino, Polars, Pandas (via `deltalake`), and
many others can all read/write the same Delta tables interoperably.

### Why Lake4Rag picked Delta over Iceberg or Hudi

| Feature                                | Delta Lake | Iceberg  | Hudi      |
|----------------------------------------|------------|----------|-----------|
| Spec maturity                          | Mature     | Mature   | Mature    |
| Open governance                        | LF (since 2022) | ASF | ASF       |
| Python-native (no JVM) reader/writer   | **yes (delta-rs)** | partial (pyiceberg) | partial (hudi-rs is new) |
| ACID MERGE                             | yes        | yes      | yes       |
| Change Data Feed                       | **yes (mature)** | yes (newer) | **yes (CDC native)** |
| Deletion Vectors                       | yes        | yes (positional deletes) | implicit via MoR |
| Time travel by version + timestamp     | yes        | yes      | yes       |
| Vacuum / retention                     | yes        | yes      | yes       |
| Z-ordering                             | yes        | sort/cluster (similar) | clustering |
| Schema evolution                       | yes        | yes (best) | yes      |
| Partition evolution                    | no         | **yes**  | partial   |
| Cloud-native streaming reader          | yes        | yes      | best      |
| Best multi-engine support              | broad      | **broadest** | narrower |
| Lake4Rag-relevant Python toolchain     | **delta-rs, Polars, DuckDB** | pyiceberg (slower) | hudi-rs (preview) |

Iceberg has the broadest multi-engine support and partition evolution. But
for a Python-first, JVM-free RAG framework where **CDF is the core
primitive** for stateful sync, Delta + `delta-rs` is unambiguously the best
fit in 2026. Iceberg's CDC story is still maturing; Hudi's Python story is
the least mature.

## 2. On-Disk Layout

A Delta table is *just* a directory.

```
s3://lake4rag/silver/chunks/
├── _delta_log/
│   ├── 00000000000000000000.json
│   ├── 00000000000000000001.json
│   ├── 00000000000000000002.json
│   ├── ...
│   ├── 00000000000000000010.checkpoint.parquet
│   ├── 00000000000000000010.json
│   ├── _last_checkpoint
│   └── _change_data/                     (if CDF enabled)
│       └── cdc-00000-xyz.snappy.parquet
├── part-00000-uuid.snappy.parquet
├── part-00001-uuid.snappy.parquet
├── part-00002-uuid.snappy.parquet
├── deletion_vector-uuid.bin               (if DV enabled)
└── ...
```

Three kinds of files matter:

1. **Parquet data files** (`part-*.parquet`) — the actual rows.
2. **JSON commit logs** (`_delta_log/N.json`) — one per commit, ordered by N.
3. **Checkpoint files** (`_delta_log/N.checkpoint.parquet`) — periodic
   roll-ups of the JSON log for fast cold reads.

Plus optional:

4. **Deletion vector files** (`deletion_vector-*.bin`) — bitmaps of "deleted
   rows in this Parquet" for soft deletes.
5. **Change Data Feed files** (`_change_data/cdc-*.parquet`) — explicit
   change records for non-trivial operations.

### 2.1 `_last_checkpoint`

A tiny JSON file that records the most recent checkpoint version, so readers
can jump straight to it instead of scanning every JSON log entry.

```json
{
  "version": 10,
  "size": 1234,
  "parts": 1,
  "sizeInBytes": 87234,
  "numOfAddFiles": 42
}
```

## 3. The Transaction Log

Every change is a **commit**. A commit is a single newline-delimited JSON
file in `_delta_log/`, named `NNNNNNNNNNNNNNNNNNNN.json` (zero-padded
20-digit version).

Each line of the file is an **action**. The most important actions:

### 3.1 `metaData`

Defines the schema, partition columns, and table configuration. Written on
table creation and on every schema/config change.

```json
{"metaData":{
  "id":"a1b2c3d4-...",
  "name":"chunks",
  "schemaString":"{\"type\":\"struct\",\"fields\":[{\"name\":\"chunk_id\",...}]}",
  "partitionColumns":["source"],
  "configuration":{
    "delta.enableChangeDataFeed":"true",
    "delta.enableDeletionVectors":"true"
  },
  "createdTime":1715811234000
}}
```

### 3.2 `add`

Adds a Parquet data file to the table. Includes statistics for data skipping.

```json
{"add":{
  "path":"source=wiki/part-00000-uuid.snappy.parquet",
  "partitionValues":{"source":"wiki"},
  "size":134217728,
  "modificationTime":1715811234000,
  "dataChange":true,
  "stats":"{\"numRecords\":1000000,\"minValues\":{\"chunk_id\":1},\"maxValues\":{\"chunk_id\":1000000},\"nullCount\":{\"chunk_id\":0}}"
}}
```

The `stats` field is what enables file skipping: a query with
`WHERE chunk_id = 42` reads only the JSON log, sees this file's range is
`1..1000000`, decides it might contain `42`, opens that file. Files outside
the range are skipped without ever being opened.

### 3.3 `remove`

Marks a Parquet data file as removed at this version. The file isn't deleted
from storage — it just stops being part of the current snapshot. Vacuum
later cleans up unreferenced files.

```json
{"remove":{
  "path":"source=wiki/part-00000-uuid.snappy.parquet",
  "deletionTimestamp":1715812000000,
  "dataChange":true,
  "size":134217728
}}
```

### 3.4 `commitInfo`

Diagnostic info about who/what wrote this commit.

```json
{"commitInfo":{
  "timestamp":1715811234000,
  "operation":"MERGE",
  "operationParameters":{
    "predicate":"\"(target.chunk_id = source.chunk_id)\""
  },
  "operationMetrics":{
    "numTargetRowsInserted":"1422",
    "numTargetRowsUpdated":"37"
  },
  "userMetadata":"{\"pipeline_run_id\":\"r-2026-05-15-abc\"}",
  "engineInfo":"delta-rs-1.5.1",
  "clientVersion":"delta-rs.1.5.1"
}}
```

Lake4Rag pipelines fill `userMetadata` with the run ID, git SHA, and plugin
versions, making every Delta commit a fully-attributable audit record.

### 3.5 `protocol`

Declares the minimum reader/writer versions and required *table features*.

```json
{"protocol":{
  "minReaderVersion":3,
  "minWriterVersion":7,
  "readerFeatures":["deletionVectors"],
  "writerFeatures":["changeDataFeed","deletionVectors"]
}}
```

The format uses "table features" (since reader v3 / writer v7) so individual
features can be opted into without bumping the global protocol number.
Lake4Rag's required minimums for `delta-rs` 1.5: reader 3, writer 7.

### 3.6 `cdc`

When CDF is enabled and a commit performs operations that aren't pure
`insert`-only appends (like UPDATE, DELETE, MERGE), the writer also emits
`_change_data/cdc-*.parquet` files and references them in the commit:

```json
{"cdc":{
  "path":"_change_data/cdc-00000-abc.snappy.parquet",
  "partitionValues":{},
  "size":12345,
  "dataChange":false
}}
```

These files contain rows with the `_change_type` metadata column populated.

### 3.7 Action ordering rules

- `metaData` and `protocol` must appear before any `add`/`remove` in the same
  commit if the metadata is changing.
- A single file may appear as `add` and `remove` across versions, but never
  both in the same commit.
- `commitInfo` is informational only — it doesn't change table state.

## 4. ACID Guarantees — How They're Achieved

Delta Lake uses **optimistic concurrency control** with **atomic commit via
file creation**.

### 4.1 Atomicity

A commit is **one file write**: `_delta_log/000...N.json`. Object stores
treat a single object PUT as atomic. The commit either succeeds entirely
(file exists, all actions visible) or fails entirely (file doesn't exist,
no state change). No half-states.

### 4.2 Consistency

A writer reads the latest version, computes the new commit, then tries to
PUT `N+1.json` *only if it doesn't already exist*:

- On AWS S3 (no native conditional PUT), `delta-rs` uses DynamoDB as a lock
  table.
- On Azure ADLS Gen2, the underlying blob storage supports `If-None-Match`
  conditional PUT natively — no extra coordination needed.
- On GCS, the `If-None-Match: *` precondition is supported natively.
- On MinIO and R2, conditional PUT via ETag works (`aws_conditional_put=etag`).

If two writers race, only one of them wins the `N+1` filename. The loser
must rebase: re-read latest, retry the operation on top, write `N+2`.

### 4.3 Isolation

Readers always see a consistent snapshot defined by a specific version
number. A read started at version 17 sees exactly the files referenced by
the cumulative state through version 17, even if a writer commits version
18 mid-read.

### 4.4 Durability

Delegated to the object store. S3, ADLS, GCS all give 11 nines of object
durability. Once a JSON commit file is acknowledged, the commit is durable.

## 5. Time Travel — In Detail

Because the log is append-only, **every past version is fully reconstructable**.

To read version N:

1. Find the most recent checkpoint with version ≤ N.
2. Apply all JSON commits from checkpoint+1 through N.
3. Compute the active file set: `add - remove`.
4. Read those Parquet files.

Reading a *timestamp* is the same, except step 1 starts by scanning
`commitInfo.timestamp` to find the commit with the largest timestamp ≤
target.

### 5.1 Retention bounds

Time travel is limited by retention:

- **Log retention** (`delta.logRetentionDuration`, default 30 days). After
  this, JSON log files older than the threshold are checkpoint-collapsed
  and the originals can be removed (the next vacuum picks them up). You
  cannot time-travel past this.
- **Data retention** (`delta.deletedFileRetentionDuration`, default 7 days).
  After this, files marked `remove` are eligible for `vacuum()` and are
  physically deleted. Time travel to *content* older than this fails.

Lake4Rag sets log retention to 30 days and data retention to 7 days by
default — generous enough for incident recovery but cheap to store.

## 6. Change Data Feed — Mechanism Deep Dive

CDF is *the* feature that makes Lake4Rag's stateful sync work. Here's how
it's actually implemented in the spec.

### 6.1 Enabling CDF

Set `delta.enableChangeDataFeed=true` in the table `configuration`. This
writes a `metaData` action that flips the flag and adds `changeDataFeed` to
`writerFeatures`. The flag is **forward-only**: once enabled, CDF is on for
all subsequent commits. (You can disable it for future commits, but you
cannot fill in historical CDF.)

### 6.2 What CDF emits per operation type

| Operation       | Emits CDC file? | Emits in-data rows? | Notes                       |
|-----------------|-----------------|---------------------|-----------------------------|
| `INSERT` only (APPEND) | no       | yes (implicit)      | Plain `add` actions; readers infer inserts |
| `DELETE`        | yes (`cdc-*.parquet` with `_change_type=delete`) | no | Original rows preserved in CDF file |
| `UPDATE`        | yes (`update_preimage` + `update_postimage`) | no | Both before & after rows |
| `MERGE`         | yes (mixed)     | partial             | Matched rows produce updates; unmatched produce inserts |
| `OVERWRITE` (truncate+insert) | yes (`delete` + `insert`) | no | Tombstone old, write new |

### 6.3 The reader algorithm

To read CDF from version `start` to `end`:

1. For each commit V in `[start, end]`:
   - For every `cdc` action: read its Parquet, project `_change_type`,
     `_commit_version=V`, `_commit_timestamp=commitInfo.timestamp`.
   - For every `add` action with `dataChange=true` and *no* corresponding
     `cdc` action in the commit: read the Parquet, emit each row with
     `_change_type=insert` and the same commit metadata.
2. Concatenate.

This is precisely what `dt.load_cdf(starting_version=N).read_all()` does
under the hood.

### 6.4 CDF storage cost

For `INSERT`-only workloads, there's **no extra cost** — CDF readers
synthesize `insert` rows from the data files themselves.

For `UPDATE`/`DELETE`/`MERGE` workloads, the CDF files duplicate the
before/after rows. For a typical Lake4Rag Silver re-ingest where ~2 % of
chunks change per run, CDF storage overhead is ~5 % of the Silver table
size — well worth it.

### 6.5 CDF retention

CDF files follow the same retention policy as data files. Set
`delta.changeDataFeedRetentionDuration` if you want to retain CDF longer
than `delta.deletedFileRetentionDuration` (rare).

## 7. Deletion Vectors

The classic Delta workflow for `DELETE x WHERE id = 1` is **copy-on-write**:
read every Parquet file containing the row, rewrite without that row, mark
the old files removed. For a 100 GB table that deletes 0.1 % of rows, this
is enormously wasteful.

Deletion vectors fix this. Instead of rewriting Parquet, the writer emits a
small *deletion vector file* — a roaring bitmap of "deleted row indices in
this Parquet" — and references it from a new `add` action that points at
the *same* Parquet file plus the DV.

```
+-----------------------------+
| part-00001-abc.parquet      |   <- unchanged on disk
| (1,000,000 rows)            |
+-----------------------------+
            ^
            | references
            |
+-----------------------------+
| add { path: "part-...parquet",        |
|       deletionVector: {                |
|         pathOrInlineDv: "deletion_vector-xyz.bin", |
|         storageType: "u",              |
|         offset: 0,                     |
|         sizeInBytes: 1234,             |
|         cardinality: 17                |  <- 17 deleted rows
|       }                                |
|     }                                  |
+-----------------------------+
```

### 7.1 Reader semantics

Readers that support DVs (reader v3 + `deletionVectors` feature) load the
DV bitmap when reading the Parquet and skip rows whose index is in the
bitmap. The Parquet file itself is untouched.

### 7.2 Physical purge

DVs are *soft* deletes. To physically remove the dead rows (free disk
space, eliminate the DV file), run `OPTIMIZE` with `purge=true` (in
`delta-rs`: `dt.optimize.compact(purge=True)`). This rewrites the Parquet
without the dead rows and drops the DV.

### 7.3 Support matrix in Delta Lake

Per the spec:

| Operation | DV support added in Delta Lake version | `delta-rs` support |
|-----------|----------------------------------------|--------------------|
| SCAN      | 2.3.0                                  | 0.16+              |
| DELETE    | 2.4.0                                  | 0.17+              |
| UPDATE    | 3.0.0                                  | 0.18+              |
| MERGE     | 3.1.0                                  | 1.0+               |

Lake4Rag enables `delta.enableDeletionVectors=true` on Silver and Gold by
default. For Gold (the largest table, with 1536-D embeddings), DVs save
significant write amplification when chunks are deprecated.

## 8. Checkpoints

Reading the log linearly is O(commits). On a busy table that's slow. So
periodically — every `delta.checkpointInterval` commits (default 10) — the
writer collapses the cumulative state into a **checkpoint Parquet file**.

A checkpoint is a single Parquet file containing one row per active `add`
action plus the latest `metaData` and `protocol`. Readers find the most
recent checkpoint via `_last_checkpoint`, load it directly (one Parquet
read), and then apply only the JSON commits *after* the checkpoint.

For Lake4Rag's Bronze table (high commit volume during initial ingest),
checkpoints make cold reads constant-time regardless of table age.

## 9. Z-Ordering & Data Skipping

Delta does **file skipping** via the `stats` field in each `add` action.
Each Parquet's per-column min/max are stored in the JSON log itself, so
file-level predicate evaluation requires only the log, not the Parquets.

By default, statistics are collected on the first 32 columns. Lake4Rag sets
`delta.dataSkippingNumIndexedCols=8` to balance log size with skipping
power for the columns we actually query on (`chunk_id`, `source`,
`ingested_at`, ...).

Z-ordering (`dt.optimize.z_order(["chunk_id"])`) physically sorts data by
the bit-interleaved Z-curve of the column values. Rows with similar
`chunk_id` end up in the same Parquet file, so range filters skip many more
files.

For Lake4Rag, Z-order Gold on `chunk_id` after every major rebuild — it
turns a `WHERE chunk_id IN (...)` lookup from a full table scan into a
single-file read.

## 10. Schema Evolution

The spec allows three flavors:

1. **Additive evolution.** Adding new (nullable) columns or widening numeric
   types is safe and supported via `schema_mode="merge"` in writes.
2. **Mutative evolution.** Drop, rename, type-narrow — requires a `metaData`
   replacement. Only safe via `schema_mode="overwrite"`, which is a full
   rewrite of the table.
3. **Column mapping.** Optional feature that decouples column *names* from
   physical Parquet field IDs. Lets you rename columns without rewriting
   data. Enabled via `delta.columnMapping.mode=name` and bumps the protocol.

Lake4Rag uses (1) freely and treats (2) as a "new versioned table" event
(create `silver/chunks_v2`, dual-write, migrate).

## 11. Why Delta Lake Specifically for Stateful RAG

A stateful RAG ingest pipeline needs:

1. **Idempotent re-ingest.** Re-running on the same corpus must produce the
   same Gold state. ACID writes + MERGE INTO content-hash predicate.
2. **Cheap incremental sync downstream.** Embedding & indexing should
   process only changed rows. **Change Data Feed.**
3. **Auditability.** "Why does chunk X have this embedding?" must answer
   from history. **Time travel + commit metadata.**
4. **Rollback.** Bad chunker pushes garbage → one command undoes it.
   **`dt.restore(version=N)`.**
5. **Cheap deletes.** GDPR / right-to-be-forgotten requests must not rewrite
   the whole table. **Deletion vectors.**
6. **Cheap reads.** Vector index loaders read a subset of columns over a
   subset of rows. **Column projection + file skipping + Z-ordering.**

Delta Lake checks every box. Iceberg checks most but its CDC is younger.
Hudi checks them all but its Python ecosystem is the least mature in 2026.

## 12. Comparison Summary

| Property                     | Delta Lake             | Iceberg              | Hudi                |
|------------------------------|------------------------|----------------------|---------------------|
| Origin                       | Databricks (2019)      | Netflix (2017)       | Uber (2017)         |
| Governance                   | Linux Foundation       | Apache               | Apache              |
| Spec doc URL                 | github.com/delta-io/delta/PROTOCOL.md | iceberg.apache.org/spec | hudi.apache.org/docs/table_management |
| File format                  | Parquet                | Parquet/ORC/Avro     | Parquet/Avro/ORC    |
| Metadata format              | JSON log + Parquet checkpoint | Manifest tree (Avro+JSON) | Timeline + metadata |
| ACID via                     | atomic file create     | atomic file create   | optimistic lock     |
| Time travel                  | yes (version & ts)     | yes (snapshot)       | yes (timeline)      |
| CDC / CDF                    | yes (CDF)              | yes (incremental scan) | **yes (native, fine-grained)** |
| Deletion vectors             | yes                    | yes (positional)     | implicit via MoR    |
| Partition evolution          | no (manual)            | **yes (in-place)**   | yes                 |
| Schema evolution             | yes                    | **yes (best)**       | yes                 |
| Python (no-JVM) lib          | **`deltalake` (delta-rs)** | `pyiceberg` (slower writes) | `hudi-rs` (preview) |
| Polars built-in              | **yes (`pl.read_delta`, `write_delta`)** | community plugin | no               |
| DuckDB                       | `delta_scan()`         | `iceberg_scan()`     | community           |
| Best for Lake4Rag            | **yes**                | future option        | not yet             |

## 13. Lake4Rag Position Statement

> The Delta Lake protocol is the table format Lake4Rag commits to. It gives
> us atomic MERGE, deletion vectors, time travel, audit trails, and — most
> importantly — Change Data Feed, the row-level event stream that makes
> incremental embedding tractable. The fact that the spec has a mature,
> Python-native, JVM-free implementation (`delta-rs`) seals the choice. We
> revisit Iceberg if its `pyiceberg` writer reaches feature parity with
> `delta-rs` MERGE+CDF in a future release.

## References

- Delta Lake home: https://delta.io/
- Delta protocol spec (canonical): https://github.com/delta-io/delta/blob/master/PROTOCOL.md
- Delta Lake repo: https://github.com/delta-io/delta
- Change Data Feed docs: https://docs.delta.io/delta-change-data-feed.html
- CDF blog: https://delta.io/blog/2023-07-14-delta-lake-change-data-feed-cdf
- Deletion vectors docs: https://docs.delta.io/delta-deletion-vectors
- Delta internals book (Japila): https://books.japila.pl/delta-lake-internals/
- Delta vs Iceberg vs Hudi (2026, RisingWave): https://risingwave.com/blog/apache-iceberg-vs-delta-lake-vs-hudi-2026/
- Delta vs Iceberg vs Hudi (2026, Dataworkers): https://dataworkers.io/resources/iceberg-vs-delta-vs-hudi/
- Delta vs Iceberg vs Hudi (Onehouse deep dive): https://www.onehouse.ai/blog/apache-hudi-vs-delta-lake-vs-apache-iceberg-lakehouse-feature-comparison
- Delta Lake Upsert blog: https://delta.io/blog/delta-lake-upsert/
- Small file compaction blog: https://delta.io/blog/2023-01-25-delta-lake-small-file-compaction-optimize
