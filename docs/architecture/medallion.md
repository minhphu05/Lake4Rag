# The Medallion Architecture in Lake4Rag

```mermaid
flowchart LR
    SRC[Source files] --> BR[(Bronze<br/>raw docs)]
    BR --> SL[(Silver<br/>cleaned chunks)]
    SL --> GD[(Gold<br/>chunks + embeddings)]
    GD -- CDF --> SK[Sinks<br/>vector DBs]
```

The Medallion (Bronze / Silver / Gold) pattern was popularised by Databricks and is now standard in modern data engineering. Lake4Rag adopts it verbatim, with one twist: the Gold table is the **Source of Truth for downstream vector databases**.

## Why three layers?

Each layer answers a different question and has a different *grain* (rows of what?).

| Layer | Grain | Question it answers |
|---|---|---|
| Bronze | one document | "What did we ingest, and when?" |
| Silver | one chunk | "What chunk are we about to embed?" |
| Gold | one embedded chunk | "What should be in the vector DB right now?" |

This separation is what makes incremental sync *cheap*:

- A doc change touches one Bronze row -> a few Silver rows -> a few Gold rows -> a few sink upserts.
- An embedding-model swap rewrites Gold but **not Silver**.
- A sink swap is a config change; nothing in Bronze / Silver / Gold moves.

## Bronze

Schema (Polars):

```python
{
    "doc_id":       Utf8,
    "source_uri":   Utf8,
    "raw_text":     Utf8,
    "content_hash": Utf8,                         # sha256 of normalised text
    "ingested_at":  Datetime("us", "UTC"),
    "parser_name":  Utf8,
    "metadata":     Utf8,                          # JSON-encoded
}
```

The Ingestor + Parser produce this table. We dedupe rows using `(doc_id, content_hash)` so re-crawling never rewrites unchanged files.

## Silver

Schema:

```python
{
    "chunk_id":         Utf8,                     # f"{doc_id}::{idx:06d}"
    "doc_id":           Utf8,
    "chunk_index":      UInt32,
    "text":             Utf8,
    "token_count":      UInt32,
    "char_count":       UInt32,
    "content_hash":     Utf8,                      # sha256 of chunk text
    "source_doc_hash":  Utf8,                      # parent Bronze hash
    "processed_at":     Datetime("us", "UTC"),
    "processor_name":   Utf8,
    "metadata":         Utf8,
}
```

The Processor produces Silver. `source_doc_hash` is critical: when a Bronze row's `content_hash` changes, the cascade-delete step removes Silver rows whose `source_doc_hash` no longer matches the current Bronze hash for that `doc_id`. That, in turn, propagates a delete event to Gold and finally to the sinks.

## Gold

Schema:

```python
{
    "chunk_id":      Utf8,
    "doc_id":        Utf8,
    "text":          Utf8,
    "embedding":     List(Float32),
    "embedding_dim": UInt32,
    "model":         Utf8,
    "content_hash":  Utf8,
    "embedded_at":   Datetime("us", "UTC"),
    "metadata":      Utf8,
}
```

The Embedder skips chunks whose `(chunk_id, content_hash)` already exist in Gold, so re-embedding only happens when the chunk actually changed.

Gold has Delta **Change Data Feed** (CDF) enabled. The Syncer reads CDF since the last sink checkpoint and emits the corresponding upserts / deletes to each downstream vector database.

## Why Delta Lake (and not raw Parquet)?

Plain Parquet is immutable: every change rewrites whole files. Delta Lake adds:

- A transaction log (`_delta_log/`) per table -> ACID even on object stores.
- Native `MERGE INTO` -> cheap idempotent upserts.
- Time-travel -> `SELECT ... VERSION AS OF 7` is a real query.
- CDF -> per-row diff stream, the secret sauce of incremental sync.

We use [`delta-rs`](https://github.com/delta-io/delta-rs) (the Rust implementation) so there is no JVM in sight. `pip install lake4rag` is all you need.

## Why these three and not five?

A common variant adds "Platinum" (business-aggregate) and "Raw" (pre-Bronze landing zone) layers. We deliberately keep things at three because:

- Raw = your existing data lake / blob store. Lake4Rag does not need to copy it.
- Platinum aggregates are out of scope for a RAG corpus -- the embedded chunk *is* the user-facing artifact.

If you really want extra layers, just point another Lake4Rag pipeline at our Gold table as its Bronze source. The framework is composable.
