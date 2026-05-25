# Guide: how incremental sync works

This guide is the **deep dive** companion to [Stateful RAG](../architecture/stateful-rag.md). It covers exactly what happens during a single `pipeline.run_incremental_sync(source=...)` call, including the algorithms used at each step.

## 1. Overall flow

```mermaid
flowchart TD
    A[discover items] --> B[parse → 3-col DF]
    B --> C[hash text → content_hash]
    C --> D{is hash already<br/>in Bronze?}
    D -- yes --> Z[skip]
    D -- no  --> E[MERGE into Bronze]
    E --> F[chunk only changed Bronze rows]
    F --> G[MERGE into Silver]
    G --> H{chunk_hash<br/>already in Gold?}
    H -- yes --> Z
    H -- no  --> I[embed → MERGE Gold]
    I --> J[CDF since checkpoint]
    J --> K[upsert / delete in each sink]
    K --> L[write per-sink checkpoint]
```

## 2. Step-by-step

### 2.1 Discover

```python
items = list(self._ingestor.discover(source))
```

The Ingestor does cheap I/O only -- it lists files / pages / objects and yields `SourceItem(uri, suggested_doc_id, metadata)`. No bytes are read yet.

### 2.2 Parse

For each item:

```python
df = self._parser.parse(item.uri)
df = df.with_columns([
    pl.lit(item.uri).alias("source_uri"),
    pl.col("raw_text").map_elements(stable_text_hash).alias("content_hash"),
    pl.lit(now_utc()).alias("ingested_at"),
    pl.lit(self._parser.name).alias("parser_name"),
])
```

`stable_text_hash` is `sha256(NFC-normalised(strip(text)))`. It is what makes "I re-crawled the same file" a no-op.

### 2.3 Pre-MERGE deduplication (Bronze)

We read existing `(doc_id, content_hash)` pairs from Bronze:

```python
existing = storage.read(StorageLayer.BRONZE, columns=["doc_id", "content_hash"])
```

Then filter the new batch to drop pairs we already have:

```python
new_bronze = bronze.filter(
    ~pl.struct(["doc_id", "content_hash"]).map_elements(
        lambda s: (s["doc_id"], s["content_hash"]) in existing_pairs
    )
)
storage.merge(StorageLayer.BRONZE, new_bronze, key="doc_id")
```

Note: `merge(..., key="doc_id")` overwrites a doc when its hash changes (because `content_hash` differs from the existing row's, so the pair is *not* in `existing_pairs` and the row is kept; the MERGE then updates the existing `doc_id` row in place).

### 2.4 Chunk only changed Bronze rows

`PolarsProcessor.process(new_bronze)` produces Silver rows. Crucially, we only chunk the *changed* docs, not all of Bronze.

Each Silver row carries `source_doc_hash = parent Bronze content_hash`. This is the key to cascading deletes (next step).

### 2.5 Cascade-delete stale Silver rows

After Bronze MERGE, a doc may have new chunks while its old chunks still live in Silver. We remove them with:

```sql
DELETE FROM silver
 WHERE doc_id = '<doc_id>' AND source_doc_hash <> '<new_hash>'
```

issued via `storage.delete(StorageLayer.SILVER, predicate=...)` (which `delta-rs` translates into a Delta `delete`).

The Silver delete commit will appear in Gold's CDF on the next read, so sinks see the corresponding deletes too.

### 2.6 MERGE Silver

```python
storage.merge(StorageLayer.SILVER, silver_changed, key="chunk_id")
```

Idempotent. Re-running on the same Bronze produces the same Silver rows (because chunk_id is deterministic).

### 2.7 Skip already-embedded chunks

Before calling the (potentially expensive) embedder, we filter Silver against existing Gold:

```python
existing_gold = storage.read(StorageLayer.GOLD, columns=["chunk_id", "content_hash"])
to_embed = silver_changed.filter(
    ~pl.struct(["chunk_id", "content_hash"]).map_elements(
        lambda s: (s["chunk_id"], s["content_hash"]) in existing_pairs
    )
)
```

Why filter on the *pair*? Because the same `chunk_id` can have a different `content_hash` if the parent doc changed. We only re-embed when the chunk text actually changed.

### 2.8 Embed and MERGE Gold

```python
gold = self._embedder.embed(to_embed)
storage.merge(StorageLayer.GOLD, gold, key="chunk_id")
```

`BaseEmbedder.embed` handles batching + retries (via `tenacity`).

### 2.9 Sync each sink via Gold CDF

```python
for sink in self._sinks:
    last_v = storage.read_checkpoint(sink.name)
    events = storage.iter_changes(StorageLayer.GOLD, starting_version=last_v, key="chunk_id")
    upserts, deletes = split_events(events)
    sink.ensure_schema(dim=...)
    sink.upsert(upserts_df)
    sink.delete(delete_ids)
    storage.write_checkpoint(sink.name, max_version_seen)
```

Each sink has its own checkpoint -- they progress independently.

## 3. Failure modes

| Failure | Effect | Recovery |
|---|---|---|
| One PDF fails to parse | Logged, captured in `SyncReport.errors`. The rest of the batch keeps going. | Fix the file or the parser; next run picks it up. |
| Embedder API 429 / 5xx | Tenacity exponential backoff with jitter. | Automatic. |
| Embedder API auth error | Bubbles up, stops the run. | Fix the key; re-run. |
| Sink down | Logged in `SyncReport.errors`, checkpoint **not** advanced for that sink. Other sinks still progress. | Bring sink back up; next run replays missed CDF. |
| Storage write fails mid-MERGE | Delta transaction is aborted; nothing is committed. | Re-run -- safe by design. |

## 4. Throughput tips

- **Parallelize at the source level**: run multiple `RAGPipeline` instances against different `source=...` slices. They safely MERGE into the same Delta tables thanks to ACID.
- **Tune `PolarsProcessor` chunk size** to your embedder's max input. Voyage / OpenAI like 512 chars. Larger chunks mean fewer (but slower) embedding calls.
- **Set `embedder.batch_size` aggressively** -- 128 is the practical max for most providers, but check provider docs.
- **Run `storage.optimize(StorageLayer.GOLD)`** weekly to compact small files. Reads on Gold get measurably faster.

## 5. Observability

Every sync returns a `SyncReport`:

```python
SyncReport(
    discovered=12,
    bronze_upserts=3,
    silver_chunks=18,
    embedded_chunks=18,
    sink_upserts=18,
    sink_deletes=4,
    duration_seconds=12.4,
    errors=[],
)
```

Wire those numbers into your monitoring of choice (Prometheus, Datadog, ...) and alert on:

- Sudden spike in `errors`.
- `discovered > 0` but `bronze_upserts == 0` for many runs (might indicate a stuck dedup hash).
- `sink_upserts == 0` while Gold version advances (sink-side bug).

Also `lake4rag.run_incremental_sync` logs at `INFO` level by default. Set `LAKE4RAG_LOG_LEVEL=DEBUG` to see per-stage details.
