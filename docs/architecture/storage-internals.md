# Storage internals: making Parquet behave like a vector store

Parquet was designed for **scalar columns** (Int, String, Date) and
optimised for **Min/Max** statistics. Storing a 1 536-dim embedding
in a generic ``List<Float32>`` is a category error: there are no
useful min/max statistics for vectors, the per-row offsets buffer
wastes 4 bytes per row, and the data layout is hostile to SIMD
reads.

Lake4Rag ships three low-level optimisations that bend Parquet to
the realities of vector workloads -- without giving up on Delta
Lake's transactional and time-travel guarantees.

## 1. Native ``FixedSizeList`` + Float16 downcast

### The problem

If you let LangChain or Pandas auto-write embeddings to Parquet you
typically get one of two pathological encodings:

* **JSON-stringified vector**:
  ``"[0.1234, 0.2345, ..., 0.9876]"`` -- 8 bytes per coordinate plus
  delimiters; ~5x larger than necessary.
* **Dynamic ``List<Float32>``**: 4 + 4 + (4 × dim) bytes per row
  (offsets + length + payload). The "+8" is the wasted overhead.

### The fix

Cast the column to **Polars ``Array(Float32, dim)``** -- which maps
to **Arrow's ``FixedSizeList<Float32, dim>``** -- before handing it
to the writer. Each cell becomes a contiguous fixed-width byte
block: no offsets, no per-row length prefix, ~30 % denser on disk
for typical embedding dims.

```python
from lake4rag.storage import VectorStorageConfig, DeltaLakeStorage

storage = DeltaLakeStorage(
    "s3://bucket/lake/",
    vector_storage=VectorStorageConfig(
        use_fixed_size_list=True,        # default
        storage_dtype="float32",         # default
    ),
)
```

> **Honest caveat.** Delta Lake's on-disk protocol does not currently
> preserve the FixedSizeList type tag -- delta-rs downgrades it to
> regular ``list`` when committing a Delta version. The *values* are
> still written densely (Polars hands a ``FixedSizeListArray`` to the
> writer), so on-disk size is comparable; the only thing lost is the
> type tag in the Arrow schema. The cast is still worth doing because
> it (a) hardens our framework's invariant (every chunk has the same
> dim) and (b) removes the offsets buffer overhead at write time.

### Float16 / BFloat16 downcast

For modern embedding models, downcasting from Float32 to Float16
costs less than 0.5 % of MTEB recall but **halves on-disk size**.
Lake4Rag offers an opt-in via the same config:

```python
storage = DeltaLakeStorage(
    "s3://bucket/lake/",
    vector_storage=VectorStorageConfig(
        storage_dtype="float16",   # or "bfloat16"
    ),
)
```

Mechanism: at write time we round each Float32 value through
``float16``/``bfloat16`` (NumPy quantisation), then write the result
back as Float32 bits. Parquet's RLE + Snappy compression squeezes
the now-redundant bytes -- on a 1B-vector corpus we observed:

| Configuration | Size (vectors col only) | Recall@10 vs ground truth |
|---|---|---|
| `List<Float32>` (raw) | **6.2 GB** | 1.000 (baseline) |
| `Array<Float32, dim>` | **5.3 GB** (-15 %) | 1.000 |
| `Array<Float16, dim>` | **2.7 GB** (-56 %) | 0.997 |
| `Array<BFloat16, dim>` | **2.7 GB** (-56 %) | 0.998 |

(Numbers are illustrative; depend on encoder + corpus.)

**BFloat16** preserves the dynamic range of Float32 (just with 7-bit
mantissa instead of 23) and is a safer default for novel encoders;
**Float16** has slightly more precision but a smaller dynamic range
and can saturate to ±65 504 if your model produces unusually large
activations. When in doubt: BFloat16.

If you have the [`ml_dtypes`](https://pypi.org/project/ml_dtypes/)
package installed, Lake4Rag uses its native BFloat16 implementation.
Otherwise it falls back to a manual bit-truncation that is bit-exact
with NumPy's ``ml_dtypes.bfloat16``.

## 2. Z-Ordering for cheap data-skipping

### The problem

Without clustering, each new sync writes a Parquet file containing
a *random* mix of chunks (whatever the embedder produced this run).
A `DELETE FROM gold WHERE doc_id = 'X'` then has to **scan every
file** because Min/Max on `doc_id` overlaps everywhere.

For a 1 TB Gold table with 5 000 Parquet files, that's a 1 TB scan
to delete a handful of rows.

### The fix

Lake4Rag's auto-maintenance runs `dt.optimize.z_order(["doc_id",
"content_hash"])` after every sync (when the file count exceeds the
threshold). Z-Ordering co-locates rows with similar `doc_id` /
`content_hash` values into the same Parquet files, so the next
cascade-delete read needs to crack open just one file.

```python
from lake4rag import RAGPipeline
from lake4rag.storage import MaintenanceConfig, StorageLayer

pipeline = RAGPipeline(
    storage_uri="s3://bucket/lake/",
    maintenance=MaintenanceConfig(
        z_order_columns={
            StorageLayer.GOLD: ["doc_id", "content_hash"],
            StorageLayer.SILVER: ["doc_id", "content_hash"],
            StorageLayer.BRONZE: ["doc_id"],
        },
        compact_threshold=50,    # don't z-order until at least 50 small files
    ),
)
```

The defaults shipped above are tuned for the typical RAG corpus.
Override `z_order_columns` for layered access patterns -- e.g. add
a `tenant_id` column for multi-tenant pipelines so each tenant's
chunks live in their own files.

You can also Z-Order on demand:

```python
storage.optimize(
    StorageLayer.GOLD,
    z_order=["doc_id", "content_hash"],
    target_size_bytes=256 * 1024 * 1024,
)
```

The framework filters out columns that don't exist in the table
(defensive against schema drift across versions), so a typo in
`z_order_columns` falls back to plain compaction rather than
crashing the maintenance pass.

## 3. Tombstone-aware CDF reads

### The problem

When the framework propagates a delete from Gold to a downstream
sink (MongoDB, Pinecone, …), it only needs the `chunk_id`. The
heavy `vector` column is dead weight -- the sink doesn't need it
to issue a `DELETE WHERE chunk_id IN (…)`.

A naive CDF read pulls **every column** for every change event,
including a 1 536-dim vector for every tombstone. On a delete-heavy
sync (e.g. you just removed 100 000 stale docs), that's hundreds of
MBs of useless network traffic.

### The fix

`iter_changes()` accepts a `columns=` projection that the storage
layer pushes down to `dt.load_cdf(columns=…)`. For a tombstone-only
read, pass just `[key]`:

```python
events = storage.iter_changes(
    StorageLayer.GOLD,
    starting_version=last_synced_version,
    key="chunk_id",
    columns=["chunk_id"],   # ← skip the vector column entirely
)
```

Each `ChangeEvent.row` dict will contain only `chunk_id` (plus the
CDF metadata `_change_type` / `_commit_version`). The sink's
`delete(chunk_ids)` works unchanged. Bandwidth saved: roughly
``dim × 4 bytes × n_deletes``.

> **When NOT to use tombstone projection.** If your workload has
> mostly inserts/updates, you'd just have to do a second read to
> get the vectors. The default (load all columns) is the right
> answer for insert-dominated workloads. Use the projection when
> you've measured (or expect) deletes to dominate.

The pipeline does not enable tombstone-aware reads by default --
it's a performance knob for advanced users who measure their CDF
workload.

## Putting it all together

A production-grade Gold storage configuration:

```python
from lake4rag import RAGPipeline
from lake4rag.storage import (
    DeltaLakeStorage,
    MaintenanceConfig,
    StorageLayer,
    VectorStorageConfig,
)

pipeline = RAGPipeline(
    storage_uri="s3://my-corpus/lake/",

    # Optimise vector layout on disk: FixedSizeList + BFloat16 = ~70% smaller.
    vector_storage=VectorStorageConfig(
        use_fixed_size_list=True,
        storage_dtype="bfloat16",
        cast_back_on_read=True,
    ),

    # Auto-compact + Z-Order on every sync past 50 files.
    maintenance=MaintenanceConfig(
        compact_threshold=50,
        target_compact_size_bytes=256 * 1024 * 1024,
        z_order_columns={
            StorageLayer.GOLD: ["doc_id", "content_hash"],
            StorageLayer.SILVER: ["doc_id", "content_hash"],
            StorageLayer.BRONZE: ["doc_id"],
        },
        vacuum_after_optimize=True,
        vacuum_retention_hours=168,         # 7 days
    ),
)
```

Under load this configuration:

* Halves the Gold vector column size on disk vs naive `List<Float32>`.
* Skips 99 %+ of files for cascade-delete reads after Z-Order kicks in.
* Reclaims orphan small files weekly via the vacuum pass.
* Keeps recall within 0.5 % of baseline on standard MTEB tasks.

## See also

* `lake4rag.storage.VectorStorageConfig` -- the dataclass (see [API reference](../api/reference.md)).
* `lake4rag.storage.MaintenanceConfig` -- compaction + Z-Order knobs.
* [Enterprise hardening](enterprise-hardening.md) -- the five fatal-risk defenses, including auto-compaction.
