# Medallion Architecture — Bronze / Silver / Gold for RAG Pipelines

> **Verdict:** The medallion pattern is the architectural backbone of
> Lake4Rag. Mapping RAG to Bronze (raw docs) → Silver (cleaned + chunked)
> → Gold (chunks + embeddings) gives us idempotency, time-travel,
> incremental sync, and a clean separation of "data engineering" concerns
> from "AI" concerns — using the same lakehouse pattern that's already won
> at every Fortune-500 data org.

---

## 1. Origin and Definition

The **medallion architecture** (also called the **multi-hop** or
**bronze-silver-gold** lakehouse) was popularized by Databricks circa
2020–2021 as the recommended layering for any data pipeline built on Delta
Lake. The canonical reference today is the Databricks blog post
*"What is the medallion lakehouse architecture?"*

Three layers represent **incremental refinement of data quality**:

| Layer  | Also called | Purpose                                          | Optimized for |
| ------ | ----------- | ------------------------------------------------ | ------------- |
| Bronze | Raw / Landing | Capture sources verbatim, append-only            | Throughput, audit, replay |
| Silver | Cleansed / Conformed | Cleaned, deduplicated, validated, joined  | Self-service analytics, ML feature prep |
| Gold   | Curated / Business / Serving | Aggregated, denormalized, ready-to-serve | BI, reporting, ML inference, RAG retrieval |

> Source: <https://www.databricks.com/blog/what-is-medallion-architecture>
> Source: <https://docs.databricks.com/en/lakehouse/medallion.html>

---

## 2. Why the Pattern Wins

1. **Replayability.** Bronze is immutable; Silver and Gold can be rebuilt
   any time without re-fetching from the source.
2. **Failure isolation.** A bug in chunking only invalidates Silver; the
   raw text in Bronze is untouched.
3. **Multi-tenant fan-out.** One Bronze can feed multiple Silver pipelines
   (e.g., one chunker for "law", one for "code", one for "product docs").
4. **Cost-effective backfills.** Adding a new embedding model only touches
   Gold — Silver is reused.
5. **Auditability.** Bronze + Delta time-travel = "what did the source look
   like when we computed yesterday's embedding?"
6. **Stateful incremental sync.** Each layer is a Delta table → Change Data
   Feed → downstream gets only the deltas (file `08-delta-change-data-feed.md`).

---

## 3. Mapping Medallion to RAG (the Lake4Rag mental model)

```mermaid
flowchart LR
    subgraph "Sources"
        PDF[(PDF)]
        HTML[(HTML)]
        DOCX[(DOCX)]
        URL[(Crawler)]
    end

    subgraph "🥉 Bronze — Raw"
        B[bronze.documents<br/>Delta table]
    end

    subgraph "🥈 Silver — Chunked"
        S[silver.chunks<br/>Delta table]
    end

    subgraph "🥇 Gold — Embedded"
        G[gold.chunk_embeddings<br/>Delta table]
    end

    subgraph "Vector DBs (sinks)"
        PGV[(pgvector)]
        QDR[(Qdrant)]
        MIL[(Milvus)]
    end

    PDF --> B
    HTML --> B
    DOCX --> B
    URL --> B

    B -- Parser+Chunker --> S
    S -- Embedder --> G

    G -. CDF .-> PGV
    G -. CDF .-> QDR
    G -. CDF .-> MIL
```

### Bronze — `bronze.documents`

Raw documents in their source form (binary blobs + metadata). This layer
is the **source of truth** — once written, never edited.

```python
# Polars + delta-rs schema
schema = {
    "doc_id":          pl.Utf8,            # stable, deterministic (e.g. SHA-256 of URI)
    "source_uri":      pl.Utf8,            # s3://bucket/key, file:///, https://, ...
    "source_type":     pl.Utf8,            # 'pdf' | 'html' | 'docx' | 'markdown' | ...
    "raw_bytes":       pl.Binary,          # original document bytes
    "content_hash":    pl.Utf8,            # SHA-256 of raw_bytes — change detection
    "size_bytes":      pl.UInt64,
    "ingested_at":     pl.Datetime("ms", time_zone="UTC"),
    "ingested_by":     pl.Utf8,            # which ingestor wrote this row
    "source_metadata": pl.Struct({...}),   # arbitrary HTTP headers / file stat / ...
}
# Partition by ingest date for cheap incremental reads
partition_by = ["ingest_date"]   # date-trunc(ingested_at, 'day')
```

**Why `raw_bytes` lives in Bronze:** if the parser library updates next year
with better PDF table extraction, we replay from Bronze without re-crawling
the source.

### Silver — `silver.chunks`

Parsed text, cleaned, normalized, and **chunked** with stable identifiers.

```python
schema = {
    "chunk_id":          pl.Utf8,         # deterministic: f"{doc_id}#{chunk_index}"
    "parent_doc_id":     pl.Utf8,         # FK to bronze.documents
    "chunk_index":       pl.UInt32,       # 0-based position within document
    "text":              pl.Utf8,         # the actual chunk text
    "text_hash":         pl.Utf8,         # SHA-256 of text — change detection across pipeline runs
    "token_count":       pl.UInt32,
    "char_count":        pl.UInt32,
    "char_start":        pl.UInt32,       # offsets back into the parsed document
    "char_end":          pl.UInt32,
    "page_number":       pl.UInt32,       # for paged formats (PDF)
    "section_path":      pl.List(pl.Utf8),# breadcrumb e.g. ["Ch 3", "Sec 3.2"]
    "language":          pl.Utf8,         # 'vi', 'en', ...
    "chunker_name":      pl.Utf8,         # 'recursive', 'sentence', 'markdown_header'
    "chunker_version":   pl.Utf8,         # semver of the chunker
    "produced_at":       pl.Datetime("ms", time_zone="UTC"),
    "extra":             pl.Struct({...}),# parser/chunker-specific metadata
}
# Enable CDF so embedders / downstream can read deltas
configuration = {"delta.enableChangeDataFeed": "true"}
```

**Idempotency rule:** `chunk_id` is deterministic from `(parent_doc_id, chunker_name, chunker_version, chunk_index)`. Re-running with the same chunker produces the same row → upsert by `chunk_id`. Changing the chunker version creates a *new* chunk row — old chunks become orphans, garbage-collected by a vacuum job.

### Gold — `gold.chunk_embeddings`

Chunks plus their embedding vectors, ready to be pushed into vector DBs.

```python
schema = {
    "chunk_id":          pl.Utf8,         # FK to silver.chunks
    "embedding":         pl.List(pl.Float32),  # the vector
    "embedding_dim":     pl.UInt16,       # 384, 768, 1536, 3072, ...
    "model":             pl.Utf8,         # 'text-embedding-3-large'
    "model_provider":    pl.Utf8,         # 'openai', 'voyage', 'local', 'cohere'
    "model_version":     pl.Utf8,         # '2024-12-01' or model checksum
    "text_hash":         pl.Utf8,         # FK to silver.chunks.text_hash — invalidation key
    "embedded_at":       pl.Datetime("ms", time_zone="UTC"),
    "cost_usd":          pl.Float64,      # per-row API cost (optional)
    "extra":             pl.Struct({...}),# embedder-specific metadata
}
configuration = {"delta.enableChangeDataFeed": "true"}
```

**Multi-model support:** Gold's primary key is `(chunk_id, model, model_version)` — you can store embeddings from *multiple models* for the same chunk and let downstream sinks pick which one to push.

---

## 4. The Promotion Rules

| Promotion          | Trigger                                                | Idempotency key             |
| ------------------ | ------------------------------------------------------ | --------------------------- |
| Source → Bronze    | Crawler emits a doc, OR `content_hash` changed         | `(source_uri, content_hash)` |
| Bronze → Silver    | Bronze CDF emits new `doc_id` OR `content_hash` changed | `chunk_id`                  |
| Silver → Gold      | Silver CDF emits chunk where `text_hash` not in Gold   | `(chunk_id, model, model_version)` |
| Gold → Vector DB   | Gold CDF emits insert/update/delete                     | `chunk_id` in vector DB     |

This is what makes Lake4Rag **stateful**: every transition is driven by
**Change Data Feed**, not "scan everything."

---

## 5. Worked Example — Re-Embedding with a New Model

Scenario: you've shipped 1M chunks with `text-embedding-3-small` (1536 dim).
A new embedder, `voyage-3-large` (1024 dim), is cheaper and 12% better on
your eval set. You want to add it without re-parsing or re-chunking.

```python
from lake4rag.pipeline import Pipeline

# Old gold rows are NOT touched. Only new (chunk_id, voyage-3-large)
# rows are written. Both models coexist in Gold.
pipe = Pipeline.from_yaml("pipeline.yaml")
pipe.embedders.add("voyage-3-large")  # adds a second embedder
pipe.run_step("embed")                 # Silver → Gold delta only

# Switch the pgvector sink to read voyage-3-large embeddings.
# Because the sink reads Gold via CDF and filters on `model`,
# it picks up the new vectors and upserts only them.
pipe.sinks["pgvector"].config.embedding_model = "voyage-3-large"
pipe.sync_incremental()
```

Bronze: untouched. Silver: untouched. Gold: gained 1M new rows (kept old
1M too, for A/B). Vector DB: 1M upserts.

This *workflow* — not just the tables — is what the medallion pattern
unlocks.

---

## 6. Storage Layout (Cloud Object Store)

```
s3://lake4rag-prod/
├── bronze/
│   └── documents/
│       └── ingest_date=2026-05-15/
│           ├── _delta_log/
│           ├── part-00000-...snappy.parquet
│           └── ...
├── silver/
│   └── chunks/
│       ├── _delta_log/
│       ├── _change_data/         ← CDF files
│       └── part-00000-...snappy.parquet
└── gold/
    └── chunk_embeddings/
        ├── _delta_log/
        ├── _change_data/         ← CDF files
        └── part-00000-...snappy.parquet
```

Each layer is a **separate Delta table**, independently versioned,
independently CDF-enabled, independently vacuumable.

---

## 7. Quality Gates Between Layers

A lightweight quality contract per layer keeps bad data from poisoning
downstream layers.

| Layer  | Quality gates                                                         |
| ------ | --------------------------------------------------------------------- |
| Bronze | `raw_bytes IS NOT NULL`, `size_bytes > 0`, `content_hash matches`     |
| Silver | `text IS NOT NULL`, `token_count > MIN_TOKENS` (e.g. 8), `language IN allowed_langs` |
| Gold   | `len(embedding) == embedding_dim`, `embedding has no NaN`, `cost_usd >= 0` |

Lake4Rag exposes these as `lake4rag.quality.Gate` rules that run as part
of the promotion step and write rejected rows into a `*.quarantine`
sibling table for inspection.

---

## 8. Time Travel & Reproducibility

Because every layer is Delta, you can answer:

- "Show me the embedding for `chunk_id=X` as it existed on 2026-04-01."
- "Re-embed the chunks that were in Silver at version 142 (last week's
  release) and compare retrieval quality vs current."
- "Roll Gold back to version 87 — the new embedder is broken."

```python
import polars as pl
from deltalake import DeltaTable

dt = DeltaTable("s3://lake4rag-prod/gold/chunk_embeddings")
dt.load_as_version(87)        # roll back, undeletably (creates a new tx)

# Time-travel read
df = pl.read_delta("s3://...", version=87)
df = pl.read_delta("s3://...", datetime="2026-04-01T00:00:00Z")
```

---

## 9. Comparison to Other Patterns

| Pattern                          | RAG mapping equivalent              | Lake4Rag verdict |
| -------------------------------- | ----------------------------------- | ---------------- |
| Lambda (batch + stream layers)   | Run the same Bronze→Silver→Gold twice | ❌ duplicate code |
| Kappa (stream-only)              | Streaming CDF instead of batch promotions | ✅ valid future direction |
| Inmon-style EDW (3NF)            | Over-modeled for unstructured text  | ❌ wrong tool     |
| Kimball-style star schemas       | "Embeddings as a fact table"        | ⚠️ overkill       |
| **Medallion (Bronze/Silver/Gold)** | Native fit                        | ✅ recommended    |

---

## 10. Anti-Patterns to Avoid

1. **"One giant Gold table."** Tempting but kills replayability.
2. **Editing Bronze.** Bronze is *append-only*. Period. Corrections happen
   in Silver via overrides, not by mutating raw history.
3. **Hard-deleting from Silver/Gold.** Use Delta `DELETE` so CDF picks it up
   and emits a `delete` change row → vector DB removes the embedding.
4. **No `text_hash` / `content_hash`.** Without content-derived hashes, you
   re-embed everything every run. Hashes turn the pipeline incremental.
5. **Embedding inside Silver.** Mixing chunking and embedding in one
   table couples concerns and makes it impossible to swap embedders
   without re-chunking.

---

## 11. The "Why Medallion is Especially Good for RAG" TL;DR

| RAG-specific pain                                          | How Medallion solves it                                  |
| ---------------------------------------------------------- | -------------------------------------------------------- |
| Embedding APIs cost real money                             | Re-use Silver, re-embed only changed chunks              |
| New model launches every quarter                           | Add a second model in Gold; A/B without rebuilding       |
| Documents change (websites update, contracts get amended)  | Bronze content_hash → cascade only changed docs through  |
| Vector DBs go down / get migrated                          | Re-stream Gold CDF from version 0 to rebuild             |
| LLM model deprecated mid-quarter                           | Backfill new model from Silver, swap atomically          |
| Need to prove *which* docs informed an LLM answer (audit)  | `chunk_id → silver.chunks → bronze.documents` — full lineage |
| Need to delete a user's docs (GDPR right-to-be-forgotten)  | `DELETE` on Bronze, cascade via CDF to all layers        |

---

## Sources

- *What is Medallion Architecture?* — Databricks blog
  <https://www.databricks.com/blog/what-is-medallion-architecture>
- *What is the medallion lakehouse architecture?* — Databricks docs
  <https://docs.databricks.com/en/lakehouse/medallion.html>
- *Medallion Architecture Best Practices in Databricks* — Tecyfy
  <https://tecyfy.com/blog/medallion-architecture-best-practices-databricks-technical-deep-dive>
- *The Databricks AI-Ready Medallion Architecture* — Medium
  <https://medium.com/@evisional/the-databricks-ai-ready-medallion-architecture-a-blueprint-for-data-driven-intelligence-e8f73dbb59d3>
- *Beyond RAG: Databricks' Unified Approach to Document Insights* — Databricks Community
  <https://community.databricks.com/t5/technical-blog/beyond-rag-databricks-unified-approach-to-document-insights/ba-p/156077>
