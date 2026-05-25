# NativeLakeSink: Vector Search on the Delta Table itself

> *"Your vector DB is a cache. Your Delta table is the truth."*
>
> **`NativeLakeSink` deletes the cache.**

Lake4Rag's `NativeLakeSink` turns your Gold Delta table directly into a queryable vector store -- **no external vector database required**. The Parquet files on S3 / ADLS / your laptop disk are the index; the search engine runs in your Python process; the Shadow Index is serialised back to the same lake.

## When to reach for it

| You ... | Pick |
|---|---|
| Are running on a budget, hate paying $5,000/mo for a managed vector DB | **NativeLakeSink** |
| Have strict data-residency / VPC requirements (no SaaS, no third-party DB) | **NativeLakeSink** |
| Re-evaluate embedding models monthly and want time-travel A/B without re-uploading | **NativeLakeSink** |
| Need sub-100ms p99 query latency at billion-scale across many concurrent users | A managed vector DB ([PgVectorSink](sinks.md), [QdrantSink](sinks.md), …) |
| Need real-time freshness (sub-second) | Streaming vector DB |

## The Dual-Search Architecture

Two engines live behind the same `NativeLakeSink` API. The framework picks one for you.

| Engine | Algorithm | Best for | Extra dep |
|---|---|---|---|
| **Brute force** | NumPy SIMD dot product over the full matrix. **Exact** KNN. | < 1M vectors. Default. | (core only) |
| **HNSW** | USearch HNSW graph, written next to Gold as a Shadow Index. **Approximate** KNN. | > 1M vectors, billion-scale. | `pip install 'lake4rag[native_lake]'` |
| **Auto** | Counts Gold rows, picks brute force or HNSW per `auto_hnsw_threshold`. | Default behaviour. | -- |

```mermaid
flowchart LR
    Q[Query text] --> E[Embedder]
    E --> V[Query vector]
    V --> S[NativeLakeSink]
    G[(Gold Delta<br/>+ vector col)] --> S
    S --> R{row count}
    R -- "< 1M" --> BF[Brute force<br/>NumPy SIMD]
    R -- "≥ 1M" --> HN[HNSW<br/>USearch index]
    BF --> H[Top-k hits]
    HN --> H
```

## 30-second usage

```python
from lake4rag import RAGPipeline, NativeLakeSink, RecursiveCharacterChunker
from lake4rag.embedder import VoyageEmbedder
from lake4rag.processors import PolarsProcessor

pipeline = (
    RAGPipeline(storage_uri="s3://my-company-data/medallion/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=64))
    .with_embedder(VoyageEmbedder(model="voyage-2"))
    .with_sink(NativeLakeSink(engine="auto"))   # <-- the magic line
)

pipeline.run_incremental_sync(source="raw_docs/")

# Query straight from the same pipeline. No second SDK, no second connection string.
results = pipeline.search(
    query="Quy định nghỉ phép năm 2026",
    top_k=5,
    filter={"department": "HR"},        # filter on Gold metadata
)
print(results)
#  shape: (5, 5)
#  ┌────────────────────────┬────────────┬───────────────────────────────┬──────────┬──────────────────┐
#  │ chunk_id               ┆ doc_id     ┆ text                          ┆ score    ┆ metadata         │
#  │ ---                    ┆ ---        ┆ ---                           ┆ ---      ┆ ---              │
#  │ Utf8                   ┆ Utf8       ┆ Utf8                          ┆ Float64  ┆ Utf8             │
#  ╞════════════════════════╪════════════╪═══════════════════════════════╪══════════╪══════════════════╡
#  │ s3://...::000007       ┆ leave.pdf  ┆ "Nhân viên được nghỉ 14 ngày…"┆  0.93    ┆ {"dept":"HR",…}  │
#  └────────────────────────┴────────────┴───────────────────────────────┴──────────┴──────────────────┘
```

## How the Shadow Index works

When `persist_index=True` (default), every successful sync ends with the engine writing its state to **`<storage_uri>/_index/`** -- right next to the Gold Parquet files in the same bucket.

```
s3://my-company-data/medallion/
├── bronze/
│   ├── _delta_log/
│   └── *.parquet
├── silver/
│   ├── _delta_log/
│   └── *.parquet
├── gold/
│   ├── _delta_log/
│   └── *.parquet
└── _index/
    ├── brute_force_v17.npz          ← Shadow Index for Gold version 17
    ├── manifest_brute_force.json
    ├── hnsw_v17.usearch             ← (HNSW) Shadow Index
    └── manifest_hnsw.json
```

On cold start (FastAPI worker reboot, new pod, …), the sink:

1. Reads Gold's current Delta version.
2. Looks for an index file matching that version.
3. If found, loads it directly into RAM (≈ instant, no rebuild).
4. If not found, fits a new index from Gold and persists it.

This is what closes the cold-start gap. Without persistence the first query after a worker restart would pay for a full Parquet scan.

## Operating modes

`NativeLakeSink` works in two distinct modes -- **the same class, transparently**.

### 1. Pipeline-integrated (the common case)

```python
pipe = (
    RAGPipeline(storage_uri="s3://...")
    .with_processor(...)
    .with_embedder(...)
    .with_sink(NativeLakeSink())
)
```

`pipeline.with_sink(NativeLakeSink())` automatically calls `sink.set_storage(self.storage)`. The sink reads Gold from the lake on demand. Re-running `pipeline.run_incremental_sync()` invalidates the in-memory cache so the next `pipeline.search()` rebuilds (or re-loads from disk).

### 2. Standalone (notebooks, tests, manual data feeds)

```python
sink = NativeLakeSink(engine="brute_force")
sink.ensure_schema(dim=64)
sink.upsert(my_polars_dataframe)        # rows accumulate in memory
results = sink.search(query_vec, k=5)
```

When no `storage` is set, the sink keeps its own in-memory state -- ideal for tests where spinning up a Delta table is overkill.

## Filters

Both engines accept the same filter dict format:

```python
pipeline.search(
    query="annual leave",
    top_k=5,
    filter={
        "doc_id": "policy_2026_v3.pdf",   # direct Gold column match
        "department": "HR",                # nested metadata JSON match
        "year": 2026,
    },
)
```

The filter is applied **before** the similarity search:

* Direct Gold columns (`doc_id`, `model`, `content_hash`, …) are matched via a vectorised Polars expression.
* Other keys are looked up inside the `metadata` JSON column.
* The filtered row indices are passed to the engine as `candidate_indices`; the engine only computes scores for those rows (or, for HNSW, rejects out-of-set candidates).

## Trade-offs (be honest)

| Pro | Con |
|---|---|
| **$0 infra cost** -- the lake bucket *is* the database. | **Cold start** on first query after reboot (Parquet load + optional index load). |
| **Data residency.** Vectors and text never leave your VPC. | Not designed for sub-second freshness; the index rebuilds per sync, not per row. |
| **No CDC.** The Gold table is the source of truth; no separate sync to maintain. | At billion scale you need an HNSW backend (USearch) for query latency. |
| **Time-travel friendly.** Each Gold version can have its own Shadow Index. | RAM still bounded by index size at query time. |
| **Multi-tenant-friendly.** Each tenant gets their own bucket prefix; no shared DB. | Concurrent writers must serialise (Delta is ACID, but a Shadow Index is not). |

## Configuration knobs

```python
NativeLakeSink(
    engine="auto",                # "auto" | "brute_force" | "hnsw"
    auto_hnsw_threshold=1_000_000,  # row count for auto switch
    metric="cosine",              # "cosine" | "ip" | "l2"
    m=16,                          # HNSW connectivity
    ef_construction=128,          # HNSW build-time exploration
    ef_search=64,                 # HNSW query-time exploration
    persist_index=True,           # Shadow Index on/off
    cache_gold_in_memory=True,    # keep loaded Gold in RAM between queries
)
```

## Comparison with other sinks

| Aspect | `NativeLakeSink` | `PgVectorSink` | `PineconeSink` | `MongoVectorSink` |
|---|---|---|---|---|
| External service | none | Postgres | Pinecone (SaaS) | MongoDB Atlas |
| Per-month infra cost (1B vectors) | ~$20 (S3) | ~$200 (Postgres VM) | ~$5,000 | ~$1,500 |
| Query latency (warm) | 5-50 ms (1M), 1-5 ms (HNSW) | 5-20 ms | 30-80 ms | 30-80 ms |
| Query latency (cold start) | 1-5 s (load) | < 1 s | < 1 s | < 1 s |
| ACID writes | Yes (Delta) | Yes | -- | -- |
| Time-travel | Yes (Delta versions) | -- | -- | -- |
| Hybrid search | -- (vector only) | with ts_vector | -- | with $text |
| Data residency | full (your bucket) | full | depends on Pinecone region | depends on Atlas region |
| Multiple sinks subscribing | yes (one Lake, N readers) | yes | yes | yes |

## When NOT to use NativeLakeSink

Be honest with yourself:

* You really do need < 50 ms p99 across thousands of concurrent users -> use a real vector DB.
* You're updating data every second (social-media feeds) -> the per-sync index rebuild becomes the bottleneck.
* You don't have a lakehouse / object storage in the first place -> the value proposition collapses.

For everything else -- enterprise corpora, regulated industries, legal/compliance use cases, multi-tenant SaaS -- this is the design that wins on cost, governance, and operational simplicity simultaneously.

## See also

* [Stateful RAG](../architecture/stateful-rag.md) -- why Lake4Rag treats Gold as the source of truth.
* [Sinks module](sinks.md) -- the standard external-DB sinks.
* [Custom sink guide](../guides/custom-sink.md) -- write your own search engine on top of Gold.
