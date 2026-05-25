# Enterprise hardening: the five fatal risks Lake4Rag defends against

Building a RAG pipeline that survives in a 50 GB-corpus, multi-tenant,
hourly-cron production environment is fundamentally different from
making one work in a Jupyter notebook. This page documents the five
defensive mechanisms Lake4Rag bakes into the framework so your team
doesn't have to discover them in a 3 AM page.

## 1. OOM (Out-of-Memory) protection -- streaming batches

**The risk.** Polars is fast precisely because it loads data into RAM.
Drop 50 GB of legal PDFs into the ingestor and the eager pipeline
will try to chunk every document at once -- crashing a 2 GB VM, a
SageMaker Processing job, or a Lambda hitting its memory cap.

**The fix.** The pipeline supports a **streaming batch mode** that
processes the discovered source items in fixed-size rounds.

```python
from lake4rag import RAGPipeline

pipeline = RAGPipeline(
    storage_uri="s3://my-data/medallion/",
    streaming_batch_size=200,      # 200 source files per Bronze->Silver->Gold round
)
```

When `streaming_batch_size > 0`:

1. The ingestor still discovers all 50 000 source URIs up-front (this
   is cheap -- it's a directory listing, not a read).
2. The pipeline iterates them in chunks of 200, running the full
   Bronze -> Silver -> Gold flow per chunk.
3. RAM usage is bounded by *one batch worth of files*, regardless of
   the total corpus size.
4. The sink sync runs once at the end (CDF picks up everything new
   in order).

The `SyncReport.batches_processed` field reports how many rounds the
pipeline executed. Layer-level counts (`bronze_upserts`,
`silver_chunks`, `embedded_chunks`) accumulate across batches.

For lazy scans of an existing layer (Bronze diff against a 1 TB Gold
table, say), `DeltaLakeStorage.scan(layer)` returns a
`pl.LazyFrame` powered by `pyarrow.dataset` -- ideal for `.collect(
streaming=True)` workflows.

## 2. The Small-File Problem -- auto-compaction

**The risk.** A 5-minute incremental sync appends one tiny Parquet
to Gold per run. After 30 days you have ~8 600 sub-1-KB files in a
single layer. The next read scans all of them, and your read
latency goes from seconds to minutes.

**The fix.** Lake4Rag's pipeline runs an **auto-maintenance pass**
at the end of every sync. The runner counts active files in each
layer; if the count exceeds the configured threshold, it issues a
Delta `OPTIMIZE` (bin-packing compaction) to consolidate small files
into 256 MB targets.

```python
from lake4rag import RAGPipeline
from lake4rag.storage import MaintenanceConfig, StorageLayer

pipeline = RAGPipeline(
    storage_uri="s3://my-data/medallion/",
    maintenance=MaintenanceConfig(
        enabled=True,
        compact_threshold=50,                    # default
        target_compact_size_bytes=256 * 1024 * 1024,
        per_layer_thresholds={
            StorageLayer.GOLD: 200,              # tolerate more files in Gold
        },
        vacuum_after_optimize=False,             # off by default
        vacuum_retention_hours=168,              # 7 days, only if vacuum on
    ),
)
```

The `SyncReport.maintenance` field records what was compacted (with
the file count before & after) and what was vacuumed. Disable the
runner entirely with `maintenance=MaintenanceConfig(enabled=False)`.

You can also call maintenance explicitly outside the sync loop:

```python
from lake4rag.storage import MaintenanceRunner, MaintenanceConfig

MaintenanceRunner(
    storage=pipeline.storage,
    config=MaintenanceConfig(compact_threshold=10),
).run(force=True)
```

## 3. The Poison Pill -- Dead Letter Queue

**The risk.** With BYOP (Bring Your Own Parser), users plug in
arbitrary Python parsers. One corrupted PDF in 10 000 raises an
unhandled exception, the pipeline crashes, and the other 9 999
files stop being processed.

**The fix.** Every parser call is wrapped in a `try / except`. On
failure, Lake4Rag captures the file URI, the doc-id, the exception
type, the message, and the **full traceback** into a Delta table at
`<storage_uri>/quarantine/`. The pipeline keeps going.

```python
report = pipeline.run_incremental_sync(source="raw_docs/")
print(report.quarantined)        # 1 (bad file isolated)
print(report.bronze_upserts)     # 9 999 (the rest sailed through)
```

Inspect the DLQ at any time:

```python
dlq = pipeline.list_quarantine()
# shape: (1, 9)
# ┌────────────┬─────────┬─────────────┬──────────────────────┬────────────────────┬──────┐
# │ source_uri ┆ doc_id  ┆ parser_name ┆ error_type           ┆ error_message      ┆ ...  │
# │ ---        ┆ ---     ┆ ---         ┆ ---                  ┆ ---                ┆ ...  │
# ╞════════════╪═════════╪═════════════╪══════════════════════╪════════════════════╪══════╡
# │ s3://.../  ┆ doc-77  ┆ docling     ┆ PdfReadError         ┆ EOF inside object  ┆ ...  │
# └────────────┴─────────┴─────────────┴──────────────────────┴────────────────────┴──────┘
```

After fixing the underlying issue (e.g. updating the parser, or
manually OCR-ing the bad PDF), re-attempt the quarantined files:

```python
# Retry every URI in the DLQ.
pipeline.requeue_quarantine()

# Or just a specific list.
pipeline.requeue_quarantine([
    "s3://my-bucket/legal/0001-broken.pdf",
])
```

Successfully re-parsed URIs are removed from the DLQ; the rest stay
with `retry_count` incremented for forensics.

Disable the DLQ entirely with `RAGPipeline(write_quarantine=False)`
-- failures will still be captured in `report.errors` but no Delta
table is written.

## 4. Split-brain DB consistency -- sink-side watermarks + idempotent UPSERT

**The risk.** The pipeline has read 50 000 events from Gold's CDF
and is partway through pushing them to MongoDB. The network drops
at row 20 000. The next sync needs to know exactly where it left
off so it doesn't (a) double-insert the first 20 000 or (b) drop
the last 30 000.

**The fix.** Two mechanisms working together:

1. **Idempotent UPSERT** keyed by `chunk_id`. Every Lake4Rag sink's
   `upsert()` is `INSERT ... ON CONFLICT DO UPDATE` (pgvector),
   `bulkWrite([UpdateOne, upsert=True])` (Mongo), `client.upsert(...)`
   (Qdrant / Milvus / Pinecone), or a dict assignment (InMemory).
   Sending the same row twice yields the same final state.

2. **Sink-side watermark.** Every sink can implement
   `read_watermark() -> int | None` and `write_watermark(version)`.
   The watermark lives **inside the sink itself** -- a tiny
   `lake4rag_meta` table (Postgres), collection (Mongo / Milvus /
   Qdrant), or sentinel vector (Pinecone). After a network drop you
   ask the sink "what version did you actually receive?" rather than
   trusting a local checkpoint that may be stale.

```python
# Lake4Rag persists in BOTH places (sink + storage) for redundancy.
sink_wm = sink.read_watermark()              # from PostgreSQL meta table
storage_wm = pipeline.storage.read_checkpoint("pgvector")  # from S3

# Pipeline always trusts the sink-side value when present.
```

Every shipped sink implements both methods (with sensible no-op
fallbacks for sinks that can't store metadata):

| Sink | Watermark storage |
|---|---|
| `InMemorySink`        | In-process attribute |
| `NativeLakeSink`      | In-process attribute |
| `PgVectorSink`        | `lake4rag_meta` table (`sink_name`, `key`, `value`) |
| `MongoVectorSink`     | `lake4rag_meta` collection |
| `QdrantSink`          | Sibling `<collection>_meta` collection |
| `MilvusSink`          | Sibling `<collection>_meta` collection |
| `PineconeSink`        | Sentinel vector in `__lake4rag_meta__` namespace |

After a sink crash, the next `pipeline.run_incremental_sync()`
reads the watermark, asks Gold for "events since version N", and
replays only the missing rows. Idempotent UPSERT does the rest.

## 5. Semantic boundary loss -- abbreviation-aware sentence tokenizer

**The risk.** A naive sentence splitter regex like `[^.!?]+[.!?]+`
shreds real-world text:

```text
"Công ty T.N.H.H. có trụ sở tại U.S.A. đang kinh doanh tốt."
```

becomes seven nonsensical fragments instead of one sentence, and
your retrieval relevance drops 10-30 % overnight.

**The fix.** The `SentenceChunker` ships an opt-in
`sent_tokenize="abbrev_aware"` strategy that recognises 80+ common
**English** + **Vietnamese** abbreviations via a two-pass
mask-and-restore approach (effectively a negative lookbehind):

```python
from lake4rag.chunkers import SentenceChunker

chunker = SentenceChunker(
    chunk_size=512,
    chunk_overlap=1,           # overlap by 1 sentence so boundary chunks share context
    sent_tokenize="abbrev_aware",
)

text = "Dr. Smith met Mr. Jones at U.S.A. headquarters. The deal closed."
chunker.chunk_text(text)
# ['Dr. Smith met Mr. Jones at U.S.A. headquarters. The deal closed.']  ← one sentence!
```

The default abbreviation list covers personal titles (`Dr.`, `Mr.`,
`Mrs.`, `Prof.`, `Sr.`, `Jr.`), Latin shorthand (`e.g.`, `i.e.`,
`etc.`, `vs.`), countries (`U.S.`, `U.K.`, `U.S.A.`), org suffixes
(`Inc.`, `Ltd.`, `Co.`, `Corp.`, `LLC`), academic titles (`Ph.D.`,
`M.D.`, `B.A.`), Vietnamese org/title abbreviations (`T.N.H.H.`,
`TS.`, `GS.`, `PGS.`, `ThS.`, `TP.`, `Q.`, `P.`), and more.

Domain-specific abbreviations? Pass `extra_abbreviations`:

```python
from lake4rag.chunkers._abbrev import split_sentences_abbrev_aware

# Medical text
sentences = split_sentences_abbrev_aware(
    "Dose: 5mg. and 10mmHg. Increase carefully.",
    extra_abbreviations=("mg", "mmHg", "kg"),
)
```

**Chunk overlap** is also implemented in every shipped chunker
(see `chunk_overlap` parameter). Recursive, fixed, token, sentence
and Markdown-header chunkers all support overlap so the LLM has
sufficient context across chunk boundaries.

## Putting it all together

A production-grade Lake4Rag configuration that defends against
every risk above:

```python
from lake4rag import RAGPipeline, NativeLakeSink, PolarsProcessor
from lake4rag.chunkers import SentenceChunker
from lake4rag.embedder import VoyageEmbedder
from lake4rag.storage import MaintenanceConfig, StorageLayer

pipeline = RAGPipeline(
    storage_uri="s3://my-corpus/lake4rag/",

    # 1. OOM defense -- bound RAM no matter how big the corpus.
    streaming_batch_size=500,

    # 2. Small-file defense -- auto-compact after every sync.
    maintenance=MaintenanceConfig(
        enabled=True,
        compact_threshold=100,
        per_layer_thresholds={StorageLayer.GOLD: 50},
    ),

    # 3. Poison-pill defense -- write parser failures to the DLQ.
    write_quarantine=True,
)

# 5. Abbreviation-aware sentence chunking for messy text.
pipeline.with_processor(
    PolarsProcessor(
        chunker=SentenceChunker(
            chunk_size=512,
            chunk_overlap=1,
            sent_tokenize="abbrev_aware",
        ),
    ),
)

pipeline.with_embedder(VoyageEmbedder(model="voyage-2"))

# 4. Split-brain defense -- sink-side watermark + idempotent upserts.
# (NativeLakeSink stores its watermark in-process; PgVector / Mongo / etc.
# store theirs sink-side. The framework picks the right path automatically.)
pipeline.with_sink(NativeLakeSink(engine="auto", persist_index=True))

report = pipeline.run_incremental_sync(source="s3://my-corpus/raw/")
print(report)
# SyncReport(discovered=12345, bronze_upserts=12000, silver_chunks=148000,
#            embedded=148000, sink_upserts=148000, sink_deletes=0,
#            quarantined=345, batches=25,
#            duration=183.4s, errors=345,
#            optimized=[<StorageLayer.SILVER: 'silver'>])
```

This is the configuration we recommend for any pipeline that crosses
the 1 GB / 100 000 chunk threshold or runs on a schedule.
