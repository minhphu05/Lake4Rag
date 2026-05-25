# Polars — The Rust DataFrame Engine Powering Lake4Rag

> **Lake4Rag's compute layer.** Polars is the in-memory, multi-threaded DataFrame
> library that performs every transformation in a Lake4Rag pipeline: parsing raw
> documents, regex cleaning, chunking, joining metadata, and ultimately writing
> Bronze/Silver/Gold Delta tables. It is the "Rust" side of the Rust-to-Rust data
> path.

## 1. What is Polars?

Polars is an open-source, columnar DataFrame library implemented in Rust with
first-class Python bindings. Unlike Pandas (built on NumPy + Python object
arrays), Polars is built directly on the **Apache Arrow** columnar memory format,
which makes it fundamentally faster, more memory-efficient, and natively
parallel.

Three properties of Polars matter for Lake4Rag:

1. **Apache Arrow native.** Every Polars `Series` *is* an Arrow buffer. Handing
   data to `delta-rs`, DuckDB, or PyArrow is a pointer pass — no serialization,
   no copies.
2. **Lazy query optimizer.** A `LazyFrame` is a query plan, not data. Polars
   reorders, pushes filters down, and prunes columns before any work runs. For
   RAG ingest, this means we can express the full Bronze→Silver→Gold pipeline
   declaratively and let the optimizer handle execution.
3. **Streaming engine.** Polars can process datasets that do not fit in memory
   by spilling to disk, which is critical when ingesting millions of documents
   on a 2 GB VM.

## 2. Current Version & Installation (May 2026)

| Package          | Latest | Released      | Min Python | Notes                                |
|------------------|--------|---------------|------------|--------------------------------------|
| `polars`         | 1.40.1 | 22 Apr 2026   | 3.10       | Pure-Rust build, default for Lake4Rag |
| `polars-lts-cpu` | 1.40.1 | 22 Apr 2026   | 3.10       | For CPUs without AVX/AVX2            |
| `polars-u64-idx` | 1.40.1 | 22 Apr 2026   | 3.10       | For frames >2^32 rows                |

Install the variant Lake4Rag uses by default (with Delta Lake interop):

```bash
pip install "polars[deltalake]==1.40.1"
```

Or with PyArrow interop (recommended for Lake4Rag, since Arrow is the bridge):

```bash
pip install "polars[deltalake,pyarrow]==1.40.1"
```

For Lake4Rag we pin to a minor release to keep `LazyFrame` plan stability and
predict `write_delta` behavior across CI runs.

### Why "Rust-based" Matters

| Concern                | Pandas (NumPy + Python) | Polars (Rust + Arrow) |
|------------------------|-------------------------|-----------------------|
| Memory model           | Row-aware, object dtype | Pure columnar (Arrow) |
| Parallelism            | Mostly single-threaded  | All ops multi-threaded |
| Vectorization          | NumPy SIMD              | Native SIMD per kernel |
| Null handling          | NaN/None mix            | Arrow validity bitmap |
| Memory copies          | Frequent                | Zero-copy where possible |
| GIL                    | Held                    | Released for compute  |
| Optimizer              | None (eager)            | Lazy plan optimizer   |

The practical effect: a Polars filter+groupby pipeline on a 10 M-row text
corpus typically runs **20–90× faster** than equivalent Pandas code and uses a
fraction of the RAM. That gap is the difference between Lake4Rag being usable
on a developer laptop and being a Databricks-only product.

## 3. Apache Arrow: The Zero-Copy Foundation

Every Polars `Series` is physically stored as one or more Arrow buffers. This
matters enormously for Lake4Rag because the two adjacent components in our
stack — `delta-rs` for the lake and `pyarrow` for the embedder I/O — both
speak Arrow natively.

```python
import polars as pl
import pyarrow as pa

df = pl.DataFrame({"doc_id": [1, 2, 3], "text": ["alpha", "beta", "gamma"]})

# Polars -> Arrow (zero-copy for primitive/utf8 types)
tbl: pa.Table = df.to_arrow()

# Arrow -> Polars (zero-copy)
df2 = pl.from_arrow(tbl)

# delta-rs write accepts Polars *or* Arrow directly — same memory.
df.write_delta("s3://lake4rag/bronze/raw_docs")
```

For Lake4Rag the chain looks like this:

```
PDF/HTML bytes
    │
    ▼  (parser plugin returns pa.Table)
Apache Arrow Table  ───►  Polars LazyFrame  ───►  delta-rs writer
                  zero-copy        zero-copy
```

No `pickle`. No JSON. No JVM serialization. Just pointers.

## 4. Lazy vs Eager Evaluation

Polars supports two execution models. Lake4Rag uses both, deliberately.

### 4.1 Eager (`pl.DataFrame`)

Operations run immediately, like Pandas. Use when:
- Working with small intermediate results (config, metadata, a single batch).
- Interactive debugging in a notebook.
- A plugin needs to inspect concrete values mid-pipeline.

```python
df = pl.DataFrame({"x": [1, 2, 3]})
df = df.with_columns(pl.col("x") * 2)  # executed now
print(df)
```

### 4.2 Lazy (`pl.LazyFrame`)

Operations build a query plan. Nothing executes until `.collect()` (eager
materialize) or `.sink_parquet()`/`.sink_csv()` (streaming write). Use when:
- Reading large inputs (`pl.scan_parquet`, `pl.scan_delta`, `pl.scan_ndjson`).
- Composing the Bronze→Silver→Gold pipeline.
- You want predicate/projection pushdown into the storage layer.

```python
plan = (
    pl.scan_delta("s3://lake4rag/bronze/raw_docs")
      .filter(pl.col("ingested_at") > pl.lit("2026-05-01"))
      .with_columns(
          pl.col("text").str.len_chars().alias("char_count"),
      )
      .select(["doc_id", "text", "char_count"])
)

# Inspect the optimized plan before running:
print(plan.explain())

df = plan.collect()  # actually runs
```

### 4.3 Streaming Engine

For datasets bigger than RAM, Polars 1.40 ships a redesigned streaming engine
with a **lock-free memory manager** and **spill-to-disk** support. Enable it
per-collect:

```python
df = plan.collect(engine="streaming")          # 1.40+ API
# legacy: plan.collect(streaming=True)
```

In Lake4Rag, the embedder stage typically uses streaming because embedding
batches must trickle through the OpenAI/Ollama client without buffering the
whole Gold table in RAM:

```python
(
    pl.scan_delta("s3://lake4rag/silver/chunks")
      .with_columns(_embed_udf(pl.col("chunk_text")).alias("embedding"))
      .sink_parquet("s3://lake4rag/gold/_staging/embeddings.parquet")
)
```

### 4.4 When to use which (Lake4Rag rule of thumb)

| Stage                                 | Mode             |
|---------------------------------------|------------------|
| Plugin config / metadata frame        | Eager            |
| Unit tests on tiny fixtures           | Eager            |
| Bronze ingest from blob storage       | Lazy (`scan_*`)  |
| Silver chunking transformations       | Lazy             |
| Gold embedding (huge, IO-bound)       | Lazy + streaming |
| CDF reader pipelines                  | Lazy             |

## 5. String Operations: The Heart of Chunking

The `str` namespace (`pl.col(...).str.*`) is the most important API surface for
a RAG framework because text chunking is fundamentally string manipulation at
columnar speed.

### 5.1 The full `str` toolbox

| Method                | What it does                                  |
|-----------------------|-----------------------------------------------|
| `str.len_chars()`     | Unicode-aware length                          |
| `str.len_bytes()`     | UTF-8 byte length (cheaper)                   |
| `str.to_lowercase()`  | Lowercase normalization                       |
| `str.strip_chars()`   | Trim whitespace / specific chars              |
| `str.contains(pat)`   | Regex (default) or literal match              |
| `str.replace(pat, r)` | First-match replace                           |
| `str.replace_all()`   | Global regex replace                          |
| `str.split(by)`       | Split into a `List[Utf8]`                     |
| `str.extract(pat, g)` | Extract regex group                           |
| `str.extract_all()`   | Extract all matches                           |
| `str.slice(off, len)` | Substring window                              |
| `str.split_exact(by, n)` | Split into fixed columns                   |
| `str.starts_with()` / `str.ends_with()` | Anchor checks               |
| `str.head(n)` / `str.tail(n)` | First/last n chars                    |
| `str.json_decode()`   | Decode JSON column to struct                  |

### 5.2 Practical example: regex cleaning for Bronze→Silver

This is the canonical Lake4Rag transform — strip boilerplate, normalize
whitespace, drop empties, before chunking.

```python
import polars as pl

bronze = pl.scan_delta("s3://lake4rag/bronze/raw_docs")

silver_prep = (
    bronze
      .with_columns(
          pl.col("text")
            .str.replace_all(r"<[^>]+>", " ")           # strip HTML tags
            .str.replace_all(r"\s+", " ")               # collapse whitespace
            .str.replace_all(r"[\u200b-\u200d\ufeff]", "")  # zero-width junk
            .str.strip_chars()
            .alias("text_clean"),
      )
      .filter(pl.col("text_clean").str.len_chars() > 50)
      .select(["doc_id", "source_uri", "text_clean", "ingested_at"])
)
```

### 5.3 Chunking by sentence with Polars regex

A sentence-based chunker that runs entirely in Polars (no Python loop):

```python
SENT_SPLIT = r"(?<=[.!?])\s+(?=[A-Z])"

silver = (
    silver_prep
      .with_columns(
          pl.col("text_clean")
            .str.split(by=SENT_SPLIT, inclusive=False)
            .alias("sentences"),
      )
      .explode("sentences")
      .rename({"sentences": "chunk_text"})
      .with_columns(
          pl.int_range(0, pl.len()).over("doc_id").alias("chunk_idx"),
      )
      .filter(pl.col("chunk_text").str.len_chars() > 20)
)
```

Key idea: **never `.apply()` a Python function over rows for chunking.** That
breaks the Rust fast path and re-introduces the GIL. Express the chunker as
`str.*` expressions and `explode()` instead.

### 5.4 Token-aware sliding-window chunking

For overlap-aware chunking (common in RAG), combine a rolling expression with
`str.split` over a tokenizer-friendly delimiter:

```python
WINDOW = 512   # approx tokens
STRIDE = 64    # overlap

chunked = (
    silver_prep
      .with_columns(
          pl.col("text_clean").str.split(" ").alias("tokens"),
      )
      .with_columns(
          pl.col("tokens").list.len().alias("n_tokens"),
      )
      .with_columns(
          pl.int_ranges(0, pl.col("n_tokens"), step=WINDOW - STRIDE)
            .alias("start"),
      )
      .explode("start")
      .with_columns(
          pl.col("tokens").list.slice(pl.col("start"), WINDOW)
            .list.join(" ")
            .alias("chunk_text"),
      )
      .filter(pl.col("chunk_text").str.len_chars() > 0)
      .select(["doc_id", "start", "chunk_text"])
)
```

This is still 100% columnar and parallelized across all CPU cores.

### 5.5 Regex notes

- Polars uses the Rust `regex` crate (no backtracking → linear time, no
  catastrophic ReDoS).
- Lookaround and backreferences are **not** supported by default. For those,
  pass `engine="regex2"` (available since 1.27) which uses `fancy-regex`.
- For literal pattern matching, always pass `literal=True` — it's faster and
  avoids surprises with `.`, `*`, etc.

## 6. `write_delta()` — The Polars ↔ delta-rs Bridge

Polars ships first-class Delta Lake writers backed by `delta-rs`. There is no
JVM, no Spark, just two Rust libraries sharing Arrow buffers.

### 6.1 Modes

```python
df.write_delta("s3://lake4rag/silver/chunks", mode="error")       # default
df.write_delta("s3://lake4rag/silver/chunks", mode="append")
df.write_delta("s3://lake4rag/silver/chunks", mode="overwrite")
df.write_delta("s3://lake4rag/silver/chunks", mode="ignore")
df.write_delta(
    "s3://lake4rag/silver/chunks",
    mode="merge",
    delta_merge_options={
        "predicate": "s.chunk_id = t.chunk_id",
        "source_alias": "s",
        "target_alias": "t",
    },
).when_matched_update_all().when_not_matched_insert_all().execute()
```

For Lake4Rag's stateful sync semantics, `mode="merge"` is the workhorse — it
performs MERGE INTO so we only write rows whose hash changed.

### 6.2 Storage options for cloud backends

```python
df.write_delta(
    "abfss://lake4rag@acct.dfs.core.windows.net/gold/embeddings",
    mode="append",
    storage_options={
        "azure_storage_account_name": "acct",
        "azure_use_azure_cli": "true",
    },
)
```

The `storage_options` keys map directly to the Rust `object_store` crate — see
`05-storage-backends.md` for the full matrix.

### 6.3 Reading back

```python
df = pl.read_delta("s3://lake4rag/silver/chunks")              # eager
lf = pl.scan_delta("s3://lake4rag/silver/chunks")              # lazy + pushdown
v3 = pl.read_delta("s3://lake4rag/silver/chunks", version=3)   # time travel
```

`scan_delta` is the preferred entry point in Lake4Rag because predicates and
column selections are pushed all the way down through delta-rs into Parquet
row-group skipping.

### 6.4 Writer properties (compression, target file size)

```python
from deltalake import WriterProperties

df.write_delta(
    "s3://lake4rag/gold/embeddings",
    mode="append",
    delta_write_options={
        "writer_properties": WriterProperties(
            compression="zstd",
            compression_level=3,
            data_page_size_limit=1_048_576,
        ),
        "target_file_size": 134_217_728,  # 128 MiB target
    },
)
```

For Gold tables with embedding columns (1536-D float32 = ~6 KB/row), `zstd`
typically halves storage versus `snappy`.

## 7. Performance Benchmarks (2026)

### 7.1 TPC-H (industry standard analytical workload)

| Scale Factor | Polars (streaming) | Pandas      | DuckDB   |
|--------------|--------------------|-------------|----------|
| SF1 (1 GB)   | 0.45 s             | ~25 s       | 0.6 s    |
| SF10 (10 GB) | 3.89 s             | ~365 s (OOM risk) | 5 s   |
| SF100 (100 GB) | 23.94 s          | crash       | 32 s     |

### 7.2 Realistic single-op micro-benchmarks (10 M rows)

| Operation                  | Polars     | Pandas     | Speedup |
|----------------------------|------------|------------|---------|
| `read_csv` (1 GB)          | 2.5 s      | 28 s       | ~11×    |
| `groupby().sum()`          | 0.45 s     | 12.5 s     | ~28×    |
| `str.contains` filter      | 0.18 s     | 4.1 s      | ~23×    |
| `str.replace_all` regex    | 0.32 s     | 8.7 s      | ~27×    |
| Sort by 2 cols             | 0.62 s     | 9.4 s      | ~15×    |
| Join (1 M × 1 M)           | 0.41 s     | 7.8 s      | ~19×    |

*Sources: tech-insider.org/polars-vs-pandas-2026, Coiled TPC-H 2026, BenchBox.*

### 7.3 Why this matters for Lake4Rag

A million-document corpus, end-to-end Bronze→Silver chunked, completes in
**single-digit minutes on a laptop** with Polars. The same pipeline in Pandas
would either crash (memory) or take an hour.

## 8. Multi-threading & SIMD

Polars exploits modern hardware automatically:

- **Per-operator thread pool.** A `groupby` shards by hash partition across all
  cores. A `filter` runs per chunk in parallel. You almost never need to think
  about it.
- **SIMD vectorization.** Numeric kernels are compiled with AVX2/AVX-512
  (regular wheel) or `polars-lts-cpu` wheel for older silicon.
- **Releases the GIL** for the duration of Rust execution, so Polars composes
  nicely with `concurrent.futures` and `asyncio` (e.g., embed N batches
  concurrently while Polars chunks the next one).

You can tune the thread pool with `POLARS_MAX_THREADS=8` env var, but the
default (all cores) is correct for a Lake4Rag worker.

## 9. The `pl.col().str.*` namespace deep dive

A few Lake4Rag-specific patterns:

### 9.1 Robust language-aware lowercase

```python
pl.col("text").str.to_lowercase()    # locale-independent ASCII semantics
```

For full Unicode case-folding (matters for German `ß`, Turkish `İ`, etc.) use
`str.normalize("NFKC")` before lowercasing.

### 9.2 Hashing a column (for change detection in MERGE)

```python
df.with_columns(
    pl.col("chunk_text").hash(seed=42).alias("content_hash"),
)
```

`hash()` returns a `UInt64` per row, parallelized. Lake4Rag uses this as the
MERGE predicate key so unchanged chunks are skipped on re-ingest.

### 9.3 Extracting metadata with named groups

```python
pat = r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})_(?P<slug>.+)\.md$"

df.with_columns(
    pl.col("filename").str.extract_groups(pat).alias("meta"),
).unnest("meta")
```

This is how Lake4Rag's filesystem parser pulls dates and slugs out of paths
without a single Python `re.match`.

### 9.4 Counting tokens (approximate, for chunking budget)

```python
df.with_columns(
    pl.col("chunk_text").str.count_matches(r"\S+").alias("approx_tokens"),
)
```

For real BPE tokenization we hand the Arrow buffer to `tokenizers` Rust crate
— another zero-copy boundary.

## 10. Streaming / Larger-than-Memory Operations

Polars' streaming engine breaks operations into "morsels" (typically ~10 k rows)
and pipelines them through the optimized plan, spilling intermediate state to
disk only when necessary.

### 10.1 Supported in streaming (1.40)

- `filter`, `select`, `with_columns`, `unique`, `sort`
- `group_by` (hashed, partitioned spill)
- `join` (hash and merge)
- `scan_parquet`, `scan_csv`, `scan_ndjson`, `scan_delta`
- `sink_parquet`, `sink_csv`, `sink_ipc`
- `interpolate`, `strptime`, `drop_nulls`, `skew`, `kurtosis`, `cov`, `corr`
  (added in 1.40)

### 10.2 Sink directly to Parquet for staging

When a Gold pipeline produces too much data to collect, sink it:

```python
(
    pl.scan_delta("s3://lake4rag/silver/chunks")
      .with_columns(_embed(pl.col("chunk_text")).alias("embedding"))
      .sink_parquet(
          "s3://lake4rag/gold/_staging/part-{part_id}.parquet",
          row_group_size=50_000,
          compression="zstd",
      )
)
```

Then commit the staged Parquet to a Delta table in a single transaction:

```python
from deltalake import write_deltalake
write_deltalake(
    "s3://lake4rag/gold/embeddings",
    "s3://lake4rag/gold/_staging/",
    mode="append",
)
```

## 11. Code Examples Tailored to Lake4Rag

### 11.1 Bronze ingest from a manifest

```python
manifest = pl.read_csv("manifest.csv")          # uri, mime, source
bronze = (
    manifest.lazy()
      .with_columns(
          parse_udf(pl.col("uri"), pl.col("mime")).alias("text"),
          pl.lit(datetime.utcnow()).alias("ingested_at"),
          pl.col("uri").hash().alias("doc_id"),
      )
      .filter(pl.col("text").is_not_null())
      .collect(engine="streaming")
)
bronze.write_delta("s3://lake4rag/bronze/raw_docs", mode="append")
```

### 11.2 Silver chunking + dedup

```python
silver = (
    pl.scan_delta("s3://lake4rag/bronze/raw_docs")
      .with_columns(
          pl.col("text").str.replace_all(r"\s+", " ").str.strip_chars(),
      )
      .with_columns(
          pl.col("text").str.split(by=r"\n\n", inclusive=False).alias("paras"),
      )
      .explode("paras")
      .with_columns(
          pl.col("paras").hash().alias("chunk_id"),
          pl.col("paras").alias("chunk_text"),
      )
      .unique(subset=["chunk_id"])
      .filter(pl.col("chunk_text").str.len_chars().is_between(40, 4000))
)

silver.collect(engine="streaming").write_delta(
    "s3://lake4rag/silver/chunks",
    mode="merge",
    delta_merge_options={
        "predicate": "s.chunk_id = t.chunk_id",
        "source_alias": "s",
        "target_alias": "t",
    },
).when_not_matched_insert_all().execute()
```

### 11.3 Reading CDF to drive incremental embedding

```python
from deltalake import DeltaTable

dt = DeltaTable("s3://lake4rag/silver/chunks")
last_processed_version = read_state("embed.cursor") or 0

cdf = dt.load_cdf(starting_version=last_processed_version).read_all()
deltas = pl.from_arrow(cdf)

todo = (
    deltas.lazy()
      .filter(pl.col("_change_type").is_in(["insert", "update_postimage"]))
      .select(["chunk_id", "chunk_text"])
      .collect()
)

# embed `todo` and MERGE into gold/embeddings
```

## 12. Gotchas Learned the Hard Way

- **`pl.read_csv` infers schema** from the first 100 rows. For unstable data,
  pass `schema_overrides={"col": pl.Utf8}`.
- **`object` dtype does not exist** — Polars has only typed columns. Mixed-type
  data must become `pl.Struct` or `pl.List`.
- **`.apply()` and `.map_elements()`** drop you back into Python. Use them only
  for genuine custom logic (e.g., calling an LLM); never for arithmetic or
  string ops that have a native expression.
- **Categorical columns** copy when crossing the Arrow boundary in older
  versions. Use `pl.Enum` for fixed-vocabulary fields instead.
- **delta-rs 1.0** changed `to_pyarrow` → `to_arrow` on the Schema class. Pin
  `polars >= 1.31` to avoid `AttributeError` in `pl.scan_delta`.
- **`pl.scan_delta` predicate pushdown** only works on partition columns and
  Parquet statistics. Z-order or partition wisely.

## 13. Lake4Rag Position Statement

> Polars is non-negotiable for Lake4Rag. It is the only Python DataFrame engine
> that combines Arrow-native zero-copy, multi-threaded execution, a real lazy
> optimizer, and out-of-core streaming — without dragging in a JVM. Every other
> piece of the stack (delta-rs, DuckDB, embedder clients) speaks Arrow to it
> directly, which keeps the medallion pipeline thermodynamically efficient: no
> data is ever serialized between stages.

## References

- Polars user guide: https://docs.pola.rs/
- Polars Python API reference: https://docs.pola.rs/api/python/stable/
- Polars GitHub: https://github.com/pola-rs/polars
- Polars 1.40 release notes: https://github.com/pola-rs/polars/releases/tag/py-1.40.0
- Polars 1.40.1 release notes: https://github.com/pola-rs/polars/releases/tag/py-1.40.1
- Strings expression guide: https://docs.pola.rs/user-guide/expressions/strings/
- `DataFrame.write_delta`: https://docs.pola.rs/api/python/stable/reference/api/polars.DataFrame.write_delta.html
- Arrow producer/consumer: https://docs.pola.rs/user-guide/misc/arrow/
- `pl.from_arrow`: https://docs.pola.rs/api/python/dev/reference/api/polars.from_arrow.html
- TPC-H benchmark (Coiled, 2026): https://docs.coiled.io/blog/tpch.html
- Polars vs Pandas 2026 benchmarks: https://tech-insider.org/polars-vs-pandas-2026/
- Benchmarking Modern Data Processing Engines (Feb 2026): https://slavadubrov.github.io/blog/2026/02/21/benchmarking-modern-data-processing-engines/
- Polars on Microsoft Fabric (endjin, Jan 2026): https://endjin.com/blog/polars-workloads-on-microsoft-fabric
