# Apache Arrow — The Zero-Copy Backbone of Lake4Rag

> **Lake4Rag's interchange layer.** Every component in the Lake4Rag pipeline —
> Polars, delta-rs, DuckDB, PyArrow, the embedder I/O batch, the vector index
> writer — speaks Apache Arrow natively. That's why a 1 GB DataFrame can move
> from "DataFrame in Polars" to "Parquet on disk in a Delta table" with zero
> bytes of serialization and zero copies. Arrow is what makes Rust-to-Rust
> work.

## 1. What is Apache Arrow?

Apache Arrow is two things:

1. **A specification** for a *language-agnostic, columnar, in-memory* data
   format. The spec describes how a column of integers, strings, structs, or
   lists is laid out in memory — down to the bit. Once you have a buffer that
   conforms to the spec, *any* library that implements Arrow can read it
   without copying.
2. **A set of implementations** of that spec (C++, Rust, Python, Java, Go,
   JavaScript, Julia, …) plus higher-level libraries built on top: PyArrow,
   Arrow Flight (RPC), Arrow Compute (kernels), Arrow Dataset (Parquet
   reader), Arrow IPC (streaming format).

Arrow is **the lingua franca of modern data**. Polars stores data in Arrow
buffers. `delta-rs` writes Arrow buffers to Parquet. DuckDB queries Arrow
buffers. `tokenizers` returns Arrow buffers. ONNX Runtime accepts Arrow
buffers. Each handoff is a pointer pass.

### Why columnar?

In a row-oriented format (CSV, JSON, JDBC), every field of a record sits next
to the next field of *that same record*. Great for OLTP — bad for OLAP.

In a columnar format, every value of a column sits next to the next value of
*that same column*. This unlocks:

- **CPU cache friendliness.** Reading 10 M `int32`s from a contiguous buffer
  fits in L2. The CPU prefetches the next 64 values for free.
- **SIMD vectorization.** Add 8 `int32`s with one AVX2 instruction; 16 with
  AVX-512. Strings, dates, booleans — same story.
- **Compression.** Run-length and dictionary encoding work column-by-column.
- **Predicate pushdown.** Skip whole pages whose `min/max` rules out a filter.

Arrow makes columnar the *in-memory* default, not just the on-disk default.

## 2. Current Version & Installation (May 2026)

| Package        | Latest  | Released     | Min Python | Wheel size |
|----------------|---------|--------------|------------|------------|
| `pyarrow`      | 24.0.0  | 21 Apr 2026  | 3.10       | ~35 MB     |
| `arrow-rs`     | 56.x    | Apr 2026     | (Rust crate) | n/a       |
| `arrow-flight` | 24.0.0  | 21 Apr 2026  | 3.10       | bundled    |

```bash
pip install "pyarrow==24.0.0"
# or via conda
conda install -c conda-forge "pyarrow=24.0.0"
```

For Lake4Rag we install PyArrow indirectly via Polars and `deltalake` (both
already depend on a compatible Arrow build), and pin only when we need a
specific PyArrow feature.

### What `24.0.0` (Apr 2026) brought

- 325 commits from 57 contributors.
- Python 3.10–3.14 wheels (3.14 final builds).
- New compute kernels (`string_view` everywhere, `binary_view` for bytes).
- Acero Arrow query engine improvements (streaming joins).
- `pa.dataset` faster Parquet metadata scan (10–30 % on partitioned datasets).

## 3. The Columnar Memory Layout

A typical Arrow column has three buffers:

```
+-----------------+   +----------------+   +------------------+
| validity bitmap |   |   offsets      |   |   values buffer  |
| (1 bit per row) |   | (Int32/Int64)  |   |   (raw bytes)    |
+-----------------+   +----------------+   +------------------+
```

- The **validity bitmap** says which rows are null. One bit per row. (No `NaN`
  ambiguity, no per-row `Optional` boxing.)
- The **offsets** buffer (for variable-length types like strings, lists)
  marks where each row's data starts and ends in the values buffer.
- The **values buffer** holds the raw bytes — UTF-8 for strings, IEEE-754
  little-endian for floats, packed structs for structs, etc.

For a fixed-width column (`Int32`), there's no offsets buffer; just validity
+ values.

### The killer property: pointers, not copies

Because the spec dictates the exact layout, two libraries that both implement
Arrow can share the *same memory*. Polars hands its `Int32` values buffer to
`delta-rs`; `delta-rs` reads bytes from that buffer when writing Parquet. No
serialization, no `pickle`, no JSON, no conversion loop.

## 4. Zero-Copy In Practice

### 4.1 Polars ↔ Arrow

```python
import polars as pl
import pyarrow as pa

df = pl.DataFrame({
    "doc_id": [1, 2, 3, 4],
    "text": ["alpha", "beta", "gamma", "delta"],
    "score": [0.91, 0.42, 0.77, 0.88],
})

# Polars -> Arrow Table (zero-copy for primitives & utf8)
tbl: pa.Table = df.to_arrow()
print(tbl.schema)
# doc_id: int64
# text:   large_string         <- Polars uses large_string by default
# score:  float64

# Arrow -> Polars (zero-copy)
df2 = pl.from_arrow(tbl)
```

The only data types that copy on the Polars boundary are `Categorical` (Polars
encodes them as `Enum` in Arrow, requires a transform) and some nested
extension types. Plain numerics, strings, structs, lists, dates, decimals all
zero-copy.

### 4.2 Polars ↔ Pandas (through Arrow)

```python
# Pandas -> Polars: goes via Arrow internally; faster than the legacy buffer
pdf = pd.read_parquet("...")
df = pl.from_pandas(pdf, schema_overrides={...})

# Polars -> Pandas
pdf2 = df.to_pandas(use_pyarrow_extension_array=True)   # zero-copy Arrow-backed
```

When you pass `use_pyarrow_extension_array=True`, the resulting Pandas DataFrame
keeps the Arrow buffers as the storage layer (Pandas 2+ ArrowDtype). No copy.
Without that flag, Pandas converts back to NumPy and does copy.

### 4.3 Arrow ↔ delta-rs

```python
from deltalake import write_deltalake, DeltaTable
import pyarrow as pa
import polars as pl

df = pl.DataFrame({"x": [1, 2, 3]})

# Polars -> delta-rs (no Arrow conversion call needed)
df.write_delta("file:///tmp/t1")

# Arrow -> delta-rs (explicit)
write_deltalake("file:///tmp/t2", df.to_arrow())

# delta-rs -> Arrow (full read)
tbl = DeltaTable("file:///tmp/t2").to_pyarrow_table()

# delta-rs -> Arrow Dataset (lazy, predicate-pushdown)
ds = DeltaTable("file:///tmp/t2").to_pyarrow_dataset()
batches = ds.scanner(
    columns=["x"],
    filter=pa.dataset.field("x") > 1,
).to_batches()
```

### 4.4 Arrow ↔ DuckDB

```python
import duckdb
import pyarrow as pa

tbl = pa.table({"x": [1, 2, 3], "y": ["a", "b", "c"]})

# DuckDB reads Arrow tables directly with no import step
duckdb.sql("SELECT y FROM tbl WHERE x > 1").fetchall()
# returns Arrow internally, again zero-copy
```

For Lake4Rag's evaluation harness we use DuckDB SQL over Arrow batches
produced by `dt.to_pyarrow_dataset()`. The whole pipeline is Arrow.

### 4.5 Arrow ↔ tokenizers (HuggingFace)

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_pretrained("bert-base-uncased")
encodings = tok.encode_batch(df["text"].to_list())
# `tokenizers` itself uses arrow-rs internally — can return Arrow buffers via
# `.to_arrow()` on certain output types in 0.20+
```

## 5. PyArrow: The Python Toolbox

### 5.1 Tables and RecordBatches

```python
import pyarrow as pa

# Build from Python dicts
tbl = pa.table({"x": [1, 2, 3], "y": ["a", "b", "c"]})

# Build from Arrow arrays
x = pa.array([1, 2, 3], type=pa.int64())
y = pa.array(["a", "b", "c"], type=pa.string())
tbl = pa.Table.from_arrays([x, y], names=["x", "y"])

# RecordBatch = Table without chunks (single contiguous batch)
batch = pa.record_batch({"x": [1, 2, 3]})

# Iterate as batches (streaming-friendly)
for rb in tbl.to_batches(max_chunksize=10_000):
    process(rb)
```

### 5.2 Compute kernels (`pyarrow.compute`)

```python
import pyarrow.compute as pc

tbl = pa.table({"x": [1, 2, 3, 4, 5]})

doubled = pc.multiply(tbl["x"], 2)              # vectorized
filtered = tbl.filter(pc.greater(tbl["x"], 2))  # SIMD predicate
mean = pc.mean(tbl["x"])
```

These are useful inside Lake4Rag plugins when you don't want to go through
the Polars expression DSL (e.g. a custom embedder that wants to compute L2
norm on the embedding column before writing).

### 5.3 Parquet I/O (`pyarrow.parquet`)

```python
import pyarrow.parquet as pq

pq.write_table(tbl, "out.parquet", compression="zstd")
back = pq.read_table("out.parquet", columns=["x"])
```

`delta-rs` uses `parquet-rs` (a Rust port) under the hood, but the *format*
is the same and `pyarrow.parquet` can read any file `delta-rs` writes.

### 5.4 Arrow IPC (in-process / streaming)

The IPC format is Arrow's "shared memory" wire format. Lake4Rag uses it for:

- Shipping batches between worker processes (Python `multiprocessing`).
- Caching intermediate plugin outputs to disk during a pipeline run.
- Sending data over a network socket without JSON overhead.

```python
import pyarrow.ipc as ipc

# Write IPC file
with pa.OSFile("batch.arrow", "wb") as sink:
    with ipc.new_file(sink, tbl.schema) as writer:
        writer.write_table(tbl)

# Read IPC file
with pa.memory_map("batch.arrow") as src:
    reader = ipc.open_file(src)
    tbl2 = reader.read_all()    # zero-copy mmap, no decode
```

### 5.5 Arrow Flight (RPC)

Flight is a high-throughput RPC protocol for shipping Arrow data over gRPC.
A 1 GB DataFrame can travel between two machines at near line speed (1.5–3
GB/s on 25 GbE) with no JSON or pickle in between.

Use case for Lake4Rag: in a distributed deployment, a coordinator can read
Silver Delta from one region and stream chunks to embedder workers in
another region via Flight rather than Parquet round-trips.

```python
from pyarrow import flight

class ChunkServer(flight.FlightServerBase):
    def do_get(self, context, ticket):
        tbl = load_chunks(ticket.ticket.decode())
        return flight.RecordBatchStream(tbl)

server = ChunkServer("grpc://0.0.0.0:8815")
server.serve()
```

```python
client = flight.connect("grpc://chunks.lake4rag.local:8815")
reader = client.do_get(flight.Ticket(b"batch-42"))
tbl = reader.read_all()
```

### 5.6 PyCapsule Interface (Arrow C Data)

Arrow recently standardized a low-level Python-level protocol called the
**PyCapsule interface**. It lets two Python libraries that both implement
Arrow share data *without* importing PyArrow. Polars 1.3+ exports it
directly; `delta-rs` 1.0+ consumes it directly.

```python
import polars as pl

df = pl.DataFrame({"x": [1, 2, 3]})

# Pass directly — no `.to_arrow()` call
write_deltalake("file:///tmp/t", df)
```

For Lake4Rag plugin authors, this means: if your plugin returns *any* object
that has `__arrow_c_stream__` or `__arrow_c_array__` defined, Lake4Rag will
ingest it zero-copy.

## 6. How Lake4Rag Specifically Benefits

Concrete cases where Arrow saves us:

### 6.1 The 5-hop pipeline is one buffer

```
parser plugin returns pa.RecordBatchReader
        │  (pointer)
Polars wraps it as a LazyFrame
        │  (pointer)
Polars produces an Arrow Table after transforms
        │  (pointer)
delta-rs writes those bytes directly to Parquet
        │  (pointer)
PyArrow reads the Parquet back as an Arrow Table
```

Each hop is a function call, not a copy. On a 10 GB Bronze ingest, this saves
30+ GB of allocations versus a Pandas-equivalent pipeline.

### 6.2 Embedder I/O is Arrow-shaped

A 100 k-row batch destined for OpenAI's embedding API:

```python
chunks_arrow = pl.read_delta("...silver/chunks", columns=["chunk_id", "chunk_text"]).to_arrow()
texts = chunks_arrow["chunk_text"].to_pylist()    # only conversion is at the HTTP boundary
embeddings = embedder.embed_batch(texts)

result = pa.table({
    "chunk_id": chunks_arrow["chunk_id"],         # reuses original buffer
    "embedding": pa.array(embeddings, type=pa.list_(pa.float32(), 1536)),
})

write_deltalake("...gold/embeddings", result, mode="append")
```

Only the final `to_pylist()` materializes Python objects, and only because
the HTTP client needs them. Everything else stays in Arrow.

### 6.3 CDF reads are Arrow-native

`dt.load_cdf().read_all()` returns a `pa.Table`. Lake4Rag pipes that
directly into Polars, filters by `_change_type`, and writes back through
MERGE — all zero-copy.

### 6.4 Vector index loaders are Arrow-native

LanceDB, Milvus's Arrow-flight ingester, Qdrant's `RecordBatchReader`
ingester — all accept Arrow. Lake4Rag's `GoldSink` plugin emits Arrow and
each vector store consumes it directly.

## 7. Arrow Type System Quick Reference

Lake4Rag plugin developers should know these:

| Arrow type            | Polars       | Use in Lake4Rag                  |
|-----------------------|--------------|----------------------------------|
| `int64`               | `Int64`      | doc_id, chunk_idx                |
| `large_string`        | `Utf8`       | chunk_text, source_uri           |
| `large_binary`        | `Binary`     | raw file bytes                   |
| `timestamp[us, UTC]`  | `Datetime`   | ingested_at, updated_at          |
| `date32[day]`         | `Date`       | publication_date                 |
| `fixed_size_list<float32, 1536>` | `Array(Float32, 1536)` | embedding vector |
| `list<float32>`       | `List(Float32)` | variable-length scores         |
| `struct<...>`         | `Struct`     | metadata blobs                   |
| `map<utf8, utf8>`     | `Struct` (Polars) | arbitrary K/V tags          |
| `dictionary<int32, utf8>` | `Enum`   | source enum, language code       |

The `fixed_size_list` for embeddings is critical: it lets Parquet treat the
embedding as a single addressable column with statistics. A `list<float32>`
of variable length cannot be Z-ordered and is harder to skip on.

## 8. Performance Notes

### 8.1 Why Arrow is fast

- **Zero-copy.** Already covered.
- **SIMD compute kernels.** PyArrow ships AVX2 and AVX-512 kernels for
  add/multiply/compare/regex.
- **No Python in the hot loop.** Once you call `pc.something()`, the work
  drops into C++ and the GIL is released.
- **Cache-friendly columnar layout.** Linear scans are 5–20× faster than
  pointer-chasing row formats.

### 8.2 Benchmark: 1 GB Parquet read

| Library                | Time   | Memory peak | Notes                  |
|------------------------|--------|-------------|------------------------|
| `pyarrow.parquet.read_table` | 0.8 s | 1.1 GB | Arrow native           |
| Polars `read_parquet`  | 0.6 s  | 1.0 GB      | also Arrow internally  |
| Pandas `read_parquet(engine="pyarrow")` | 1.8 s | 2.4 GB | Arrow → NumPy copy     |
| Pandas `read_parquet(engine="fastparquet")` | 4.5 s | 1.9 GB | No Arrow         |

The 2× memory peak in Pandas is the cost of *not* keeping the data in Arrow.

## 9. Common Pitfalls

- **`int64` vs `int32` mismatches across libraries.** Pin types in your
  Arrow schemas — letting type inference run on every batch is a recipe for
  partition writes to fail.
- **`string` vs `large_string`.** Polars defaults to `large_string` (64-bit
  offsets); some older PyArrow code uses `string` (32-bit). Convert with
  `pa.compute.cast(arr, pa.large_string())` if needed.
- **`Dictionary` encoding.** Useful for high-cardinality categorical columns
  but introduces a one-time copy when shipped across some boundaries.
- **`Categorical` is a Polars dtype, not an Arrow type.** Arrow's analog is
  `dictionary<int32, utf8>`. The conversion costs one copy.
- **Decimal scales must match.** Mixing `decimal128(38, 9)` with
  `decimal128(38, 18)` in a concat is a hard error.

## 10. Lake4Rag Position Statement

> Apache Arrow is the substrate that makes Lake4Rag possible. Without Arrow's
> zero-copy memory model, the Polars → delta-rs handoff would require
> serialization at every stage and we would lose the 10–30× performance
> advantage that makes the framework viable on a laptop. Lake4Rag does *not*
> need to expose Arrow as a top-level concept to most users, but every plugin
> author should know that returning a `pa.Table` or any object implementing
> the Arrow PyCapsule interface buys them zero-copy ingestion into the
> pipeline.

## References

- Apache Arrow home: https://arrow.apache.org/
- Arrow Format spec: https://arrow.apache.org/docs/format/Columnar.html
- PyArrow docs: https://arrow.apache.org/docs/python/index.html
- PyArrow on PyPI: https://pypi.org/project/pyarrow/
- Arrow 24.0.0 release notes (Apr 2026): https://arrow.apache.org/release/24.0.0.html
- Arrow IPC: https://arrow.apache.org/docs/python/ipc.html
- Arrow Flight: https://arrow.apache.org/docs/python/api/flight.html
- Arrow Compute kernels: https://arrow.apache.org/docs/python/compute.html
- PyCapsule interface spec: https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html
- Polars Arrow producer/consumer guide: https://docs.pola.rs/user-guide/misc/arrow/
- `pl.from_arrow`: https://docs.pola.rs/api/python/stable/reference/api/polars.from_arrow.html
- DuckDB Arrow integration: https://duckdb.org/docs/api/python/data_ingestion#arrow
