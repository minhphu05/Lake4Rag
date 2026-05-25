# Stateful RAG: incremental sync explained

The single most expensive bug in a production RAG system is *re-embedding everything every night*. Lake4Rag avoids it by treating the corpus as a **stateful, versioned data product**, not as a one-shot ETL run.

## The seven-step incremental sync

When you call `pipeline.run_incremental_sync(source=...)`:

```mermaid
sequenceDiagram
    autonumber
    participant U as User code
    participant I as Ingestor
    participant P as Parser (BYOP)
    participant Br as Bronze (Delta)
    participant Pr as Polars Processor
    participant Si as Silver (Delta)
    participant Em as Embedder
    participant Go as Gold (Delta)
    participant Sk as Sink (vector DB)

    U->>I: discover(source)
    I->>P: each item
    P-->>U: doc_id, raw_text, metadata
    Note over Br: hash(raw_text) ⇒ skip duplicates
    U->>Br: MERGE (changed rows only)
    U->>Pr: process(changed Bronze)
    U->>Si: MERGE chunks; cascade-delete stale chunks
    U->>Em: embed(only chunks not yet in Gold)
    U->>Go: MERGE new Gold rows
    Note over Go,Sk: load_cdf(since last checkpoint)
    Go-->>Sk: insert / update / delete events
    U->>Go: write checkpoint per sink
```

## Three forms of "what changed?"

Lake4Rag detects change at three different scopes:

| Scope | Mechanism | Effect |
|---|---|---|
| **File** | `content_hash` of normalised text | Re-crawled but unchanged files cost zero. |
| **Chunk** | `(chunk_id, content_hash)` already in Gold | Re-process a doc, only the *changed* chunks are re-embedded. |
| **Sink** | Per-sink Delta version checkpoint | Several sinks can sync at different cadences. |

## Cascading deletes

When a Bronze document changes, its *old* chunks must disappear from Silver and Gold (otherwise stale chunks linger forever).

We detect this via `source_doc_hash`: every Silver row carries the parent Bronze hash that produced it. After each Bronze MERGE, we issue:

```sql
DELETE FROM silver WHERE doc_id = '<doc>' AND source_doc_hash <> '<new_hash>'
```

Delta CDF sees that delete, propagates it through Gold, and the Syncer then issues `delete()` calls to each registered sink.

## Time-travel for free

Because every write to Bronze / Silver / Gold is a Delta commit, you can ask:

```python
from deltalake import DeltaTable

dt = DeltaTable("file:///tmp/lake4rag-demo/gold")

# what did Gold look like at version 7?
old = dt.to_pyarrow_table(load_options={"version": 7})

# or 24 hours ago
yday = dt.to_pyarrow_table(load_options={"timestamp": "2026-05-14T00:00:00Z"})
```

This makes audits, regression tests, and "why did this answer change?" investigations dramatically easier than they are with a stateless ETL script.

## Multiple sinks, independent watermarks

```python
pipeline.with_sink(PgVectorSink(connection_string=...)) \
        .with_sink(MongoVectorSink(connection_string=...)) \
        .with_sink(InMemorySink())   # for smoke tests
```

Each sink keeps its own checkpoint under `<storage_uri>/_checkpoints/sink_<name>.json`. If MongoDB is down for a day, pgvector keeps moving; once Mongo comes back, only the *missed* CDF events get replayed.

## Failure isolation

- A single bad PDF logs a warning and is skipped; the rest of the batch keeps going. The error is captured in `SyncReport.errors`.
- A sink failure does not abort the run -- other sinks still progress, and the failing one will retry from the last good checkpoint on the next sync.
- An embedder transient error triggers exponential backoff with jitter via `tenacity`. Permanent errors (auth, 4xx) bubble up and stop the run, as they should.

## Concurrency notes

- A single pipeline instance is **synchronous**. For higher throughput, run multiple pipelines in parallel, each pointed at a different `source` -- they will safely MERGE into the same Delta tables thanks to Delta's ACID guarantees.
- Sinks may use their underlying SDK's connection pool; check the per-sink documentation for tuning knobs.
- We deliberately do not start a thread pool for you; you control concurrency at the orchestration layer (Airflow, Dagster, Kubernetes, ...).
