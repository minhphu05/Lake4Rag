# Lake4Rag vs LangChain — Honest Side-by-Side

> **Why this page?** LangChain is the obvious incumbent in the Python
> RAG space. We built Lake4Rag in a different direction on purpose, and
> users deserve to see the trade-offs spelled out clearly. This page
> compares the two on every dimension that matters for a production
> RAG pipeline, then explains the **five LangChain ideas we
> deliberately ported** and the **five we deliberately left out**.

## TL;DR

| Dimension | LangChain | Lake4Rag |
|---|---|---|
| **Scope** | Everything (LLMs, agents, prompts, parsers, vector stores, retrievers, chains, callbacks…) | Data ops only — parse → chunk → embed → store → search. No LLM wrappers. |
| **Storage abstraction** | `VectorStore` interface, dozens of cloud backends. Stateful sync via `RecordManager` (SQL-backed). | A **lakehouse** (Delta Lake on object storage). State is the storage — no separate metastore. |
| **Compute** | Per-call Python loops. Parallelism via async + threadpools. | Polars (Rust, multi-threaded, vectorised) end-to-end. Zero-copy Arrow into `delta-rs`. |
| **JVM dependency** | None | None — `delta-rs` is pure Rust. Same property, same way. |
| **Incremental sync** | `RecordManager` checks per-doc hash and upserts. Requires a side metadata DB (SQLAlchemy). | Delta Change Data Feed (CDF) drives sync. Watermarks live in object storage. No side DB. |
| **Vector search** | Always external (Pinecone / Weaviate / Chroma / Mongo / pgvector / FAISS / etc.) | **In-lake**: BruteForce or HNSW directly on Delta. External sinks still supported. |
| **Document loaders** | 100+ first-party loaders | `UniversalParser` covers ~25 common formats with optional deps + BYOP. |
| **Splitters** | 20+ splitters incl. `RecursiveCharacterTextSplitter.from_language(...)`, `HTMLHeaderTextSplitter`, etc. | 6 splitters (Fixed, Recursive, Token, Sentence, MarkdownHeader, **HTMLHeader**). `RecursiveCharacterChunker.from_language(...)` for 25+ languages. BYOC pluggable. |
| **Embedding cache** | `CacheBackedEmbeddings` (file/in-memory key-val store). | `EmbeddingCache` wrapper + Gold-table `content_hash` dedup at the storage layer. Two layers, complementary. |
| **MMR / diversified search** | `vector_store.max_marginal_relevance_search(...)` | `NativeLakeSink.search_mmr(...)` |
| **Parent-doc retrieval** | `ParentDocumentRetriever` | `NativeLakeSink.search_with_parent_doc(...)` |
| **Bad-data handling** | None built in. | Dead Letter Queue (DLQ) on the lake itself + `requeue_quarantine()` API. |
| **Memory / streaming** | Limited; loads everything into `Document` lists. | `streaming_batch_size` keeps RAM bounded for million-doc syncs. |
| **Storage-level optimisation** | Not the framework's concern. | `VectorStorageConfig` (FixedSizeList, Float16/BFloat16), Z-Ordering, tombstone-aware CDF. |
| **Runtime** | CPython | CPython, optimised on the hot path by Polars + `delta-rs` (Rust). Same target environment. |
| **License** | MIT | Apache 2.0 |

## What we ported from LangChain

Each of these landed as a first-class Lake4Rag API. The implementations
fit Lake4Rag's design (Polars-vectorised where possible, lake-native
where natural).

### 1. `Language` enum + `from_language()` factory

LangChain ships predefined recursive separators for ~25 source-code
languages. We ported the registry verbatim (also Apache 2.0 → Apache 2.0)
and exposed it as:

```python
from lake4rag import Language, RecursiveCharacterChunker

chunker = RecursiveCharacterChunker.from_language(
    Language.PYTHON, chunk_size=512, chunk_overlap=64
)
```

The actual splitting still runs through Lake4Rag's vectorised
`chunk_dataframe(...)` path, so a million-row Bronze table chunks just
as fast as before.

### 2. `HTMLHeaderChunker`

LangChain's `HTMLHeaderTextSplitter` splits HTML at `<h1>` / `<h2>` /
`<h3>` boundaries and attaches the header path to metadata. We mirror
the API and add the breadcrumb to each chunk's metadata JSON
(`{"header_path": "Page > Section A > A.1"}`). Useful for citation
breadcrumbs in RAG UIs.

```python
from lake4rag import HTMLHeaderChunker

chunker = HTMLHeaderChunker(max_depth=3, attach_header_path=True)
chunks = chunker.chunk_text(html_content)
```

Uses BeautifulSoup when available, falls back to stdlib `html.parser`.

### 3. `EmbeddingCache` (cache wrapper)

LangChain's `CacheBackedEmbeddings` wraps any embedder with a key-value
store. We do the same with `EmbeddingCache`:

```python
from lake4rag.embedder import VoyageEmbedder, EmbeddingCache

cached = EmbeddingCache(
    VoyageEmbedder(model="voyage-2"),
    cache_path="./.embed_cache.jsonl",
    flush_every=100,
)
pipe.with_embedder(cached)

print(cached.cache_stats)   # CacheStats(hits=1234, misses=56)
```

This is **complementary** to Lake4Rag's existing Gold-table
content-hash dedup. The Gold dedup prevents re-embedding *chunks that
already exist in the lake*. The cache also handles **ad-hoc query
embeddings** — exactly the pattern where a chatbot embeds the same
query a thousand times.

### 4. MMR (Maximal Marginal Relevance) search

LangChain's `max_marginal_relevance_search` diversifies retrieval. We
add the same to `NativeLakeSink`:

```python
hits = sink.search_mmr(
    query_embedding,
    k=5,
    fetch_k=20,         # candidate pool
    lambda_mult=0.5,    # 0.0=diversity, 1.0=relevance
    filter={"department": "HR"},
)
```

`lambda_mult=1.0` is identical to plain `search(...)`; `lambda_mult=0.0`
maximises spread. Default `0.5` is a sensible mid-point.

### 5. Parent-doc retrieval

LangChain's `ParentDocumentRetriever` indexes small chunks but returns
the parent document text — a *small-to-big* pattern. We add:

```python
hits = sink.search_with_parent_doc(
    query_embedding,
    k=5,
    unique=True,    # de-dupe by doc_id
)
# hits.parent_text now contains the full Bronze text for each doc.
```

When a `BaseStorage` is wired up, the result enriches each row with the
full `parent_text` from Bronze. When standalone, it just dedupes by
`doc_id`.

## What we deliberately left out

LangChain has a *huge* surface. These pieces don't fit Lake4Rag's
positioning, so we don't ship them. (Users can always wire them on top
— Lake4Rag is the data plane, not the application.)

### 1. LLM wrappers (`ChatOpenAI`, `ChatAnthropic`, …)

Not our problem. Lake4Rag stops at "give me the top-k chunks."
What you do with them — chat completion, agentic flows, RAG fusion —
is your application code, and there are far better libraries for that
(LangChain, LlamaIndex, raw SDKs).

### 2. Chains / `LCEL` / pipelines-of-LLM-calls

Same reason. We don't model "an LLM call" as a primitive. Once you
have your retrieved chunks, you call your LLM directly.

### 3. Agents and tool-calling

Way out of scope. Use AutoGen, LangGraph, OpenAI's function calling,
or whatever fits your use case.

### 4. Prompt templates / output parsers

Same — your application's job, not the data-pipeline framework's.

### 5. The `RecordManager` SQL metastore

LangChain's incremental indexing depends on a SQLAlchemy-backed
`RecordManager` table that tracks per-document hashes. We considered
porting it but rejected the design: it adds an *external dependency*
(another DB to provision, monitor, back up) for state that **Delta
Lake already tracks for free**. Our Gold-table `content_hash` column
plus Delta CDF give us the same semantics with zero side metastore.

## Architecture diff in one diagram

```
LangChain (typical RAG):                Lake4Rag:

  source files                            source files
       │                                       │
       ▼                                       ▼
   DocumentLoader                       UniversalParser (BYOP)
       │                                       │
       ▼                                       ▼
   TextSplitter                         BaseChunker  ─→ Silver Delta table
       │                                       │
       ▼                                       ▼
   Embeddings ─→ external KV cache      BaseEmbedder  + EmbeddingCache (optional)
       │                                       │
       ▼                                       ▼
   VectorStore  (Pinecone /             NativeLakeSink   OR   external sink
   Weaviate / Chroma / …)                (Delta + HNSW)        (BYOS)
       ▲                                       ▲
       │  RecordManager (SQL DB)               │  Delta CDF + watermark
       │  tracks per-doc hash                  │  in object storage
       └──────── separate metastore            └──── state == storage
```

## When to pick which

| You want… | Pick |
|---|---|
| LLM agents, chains, prompt templating | **LangChain** (or LlamaIndex) |
| A large existing zoo of vector-store integrations | **LangChain** |
| Lakehouse-native incremental sync at million-doc scale | **Lake4Rag** |
| Eliminate the external vector DB ($$$) and run search on the lake itself | **Lake4Rag** |
| ACID transactions, time travel, CDF on your RAG corpus | **Lake4Rag** (Delta) |
| Polars/Arrow performance on the data pipeline | **Lake4Rag** |
| Run a batch RAG ingest on a 2 GB VM with no JVM and no side DB | **Lake4Rag** |

## They compose

Nothing stops you from using both. A common pattern:

```python
# Data plane: Lake4Rag for ingest + native search
from lake4rag import RAGPipeline, NativeLakeSink

pipe = RAGPipeline(storage_uri="s3://my-corpus/lake/")
pipe.with_sink(NativeLakeSink(engine="hnsw"))
pipe.run_incremental_sync(source=...)

# Application: LangChain for the chat layer
chunks = pipe.search(query="...", top_k=5)
# … then feed those chunks into your favourite LLM stack
```

The data lives in your lake, the search runs in process, and the
application layer is whatever serves you best.

---

> **Sources & licensing.** The `Language` enum and the language
> separator lists are adapted from
> [`langchain-text-splitters`](https://github.com/langchain-ai/langchain/tree/master/libs/text-splitters)
> (Apache License 2.0). The MMR algorithm description follows
> Carbonell & Goldstein (SIGIR 1998). Both are credited in the
> respective source files.
