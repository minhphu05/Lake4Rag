# LlamaIndex — Competitive Analysis vs. Lake4Rag

> **Bottom line up front.** LlamaIndex is the de-facto "framework for RAG" in 2026 — a deep, query-time-centric toolkit with an `IngestionPipeline` that does basic deduplication via a `DocumentStore`. But its state management is a per-object key-value store, not a versioned data lake. There is **no native concept of a Bronze/Silver/Gold corpus on Delta/Iceberg, no Change Data Feed, no DataFrame-native processing, and no time-travel**. Lake4Rag is what you reach for when an `IngestionPipeline` has outgrown a single `SimpleDocumentStore` and you need a real lakehouse underneath.

---

## 1. What it is

LlamaIndex (originally GPT Index, by Jerry Liu) is an open-source data framework for LLM applications, with retrieval-augmented generation as its centre of gravity. It ships abstractions for loading, parsing, embedding, indexing, retrieving, post-processing, and querying — plus a large ecosystem of `llama-hub` connectors.

| Attribute | Value |
|---|---|
| Repository | <https://github.com/run-llama/llama_index> |
| Latest version | **v0.14.22** (released 14 May 2026) |
| Prior milestone | v0.14.16 (10 March 2026) |
| GitHub stars | **~49.4k** |
| License | MIT |
| Primary language | Python |
| Backing company | LlamaIndex Inc. (commercial: LlamaCloud, LlamaParse) |

Sources: [GitHub](https://github.com/run-llama/llama_index), [v0.14.16 release notes](https://github.com/run-llama/llama_index/releases/tag/v0.14.16).

---

## 2. Architecture overview

LlamaIndex's mental model is **Documents → Nodes → Index → Retriever → Query Engine**. Storage is abstracted behind three pluggable stores:

```
┌──────────────────────────────────────────────────────────────┐
│                     IngestionPipeline                         │
│                                                              │
│  Documents ─► Transformations ─► Nodes ─► VectorStoreIndex   │
│       │                              │                       │
│       └────────► DocumentStore ◄─────┘                       │
│                  (dedup / state)                              │
│                                                              │
│  Storage layer: SimpleDocumentStore | Redis | Mongo | …      │
│                 SimpleIndexStore    | Redis | Mongo | …      │
│                 VectorStore         | 40+ backends           │
└──────────────────────────────────────────────────────────────┘
```

- **`DocumentStore`** — abstract base class with methods to add/get/delete documents and manage **document hashes for deduplication**. Default implementation is `SimpleDocumentStore` (a JSON file).
- **`IndexStore`** — stores index metadata. Default: `SimpleIndexStore` (also JSON on disk).
- **`VectorStore`** — pluggable backend (Pinecone, Qdrant, Weaviate, Chroma, pgvector, Milvus, …).

The three stores are bundled into a `StorageContext`. They can each be swapped to a hosted backend (Redis, Mongo, S3) for production.

Source: [LlamaIndex Storage Customization](https://developers.llamaindex.ai/python/framework/module_guides/storing/customization/).

---

## 3. Document ingestion pipeline

The `IngestionPipeline` is the closest LlamaIndex analogue to Lake4Rag's `RAGPipeline`. It chains together:

```python
from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline, DocstoreStrategy
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.vector_stores.qdrant import QdrantVectorStore

pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=512, chunk_overlap=50),
        OpenAIEmbedding(),
    ],
    docstore=SimpleDocumentStore(),
    vector_store=QdrantVectorStore(...),
    docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
)

nodes = pipeline.run(documents=[Document(text="...")])
```

**`DocstoreStrategy`** is LlamaIndex's incremental-sync knob and it accepts three values:

| Strategy | Behaviour |
|---|---|
| `UPSERTS` *(default)* | Checks document IDs; re-runs transformations if hash changed. |
| `DUPLICATES_ONLY` | Only inserts; ignores updates and deletes. |
| `UPSERTS_AND_DELETE` | Like UPSERTS, but also deletes documents no longer present in the input. |

This is genuinely useful, but is built on a key-value `docstore.get_all_document_hashes()` scan — **not** on a transactional log of row-level changes. A bug as recent as v0.14.15 silently downgraded the strategy to `DUPLICATES_ONLY` when no vector store was attached (see [Issue #20823](https://github.com/run-llama/llama_index/issues/20823)).

Sources: [Ingestion API](https://developers.llamaindex.ai/python/framework-api-reference/ingestion/), [DocstoreStrategy enum](https://developers.llamaindex.ai/typescript/framework-api-reference/enumerations/docstorestrategy/), [PR #9643](https://github.com/run-llama/llama_index/pull/9643).

---

## 4. Chunking strategies

LlamaIndex ships an unusually rich library of "node parsers":

- `SentenceSplitter`, `TokenTextSplitter` — naive size-based.
- `SentenceWindowNodeParser` — keeps surrounding sentences as metadata for richer retrieval.
- `HierarchicalNodeParser` — produces parent/child node trees for the `AutoMergingRetriever`.
- `SemanticSplitterNodeParser` — splits by embedding similarity (uses an embedder).
- `MarkdownNodeParser`, `JSONNodeParser`, `HTMLNodeParser` — format-aware.
- `CodeSplitter` — language-aware (tree-sitter under the hood).

All operate row-by-row in Python on `Document`/`Node` objects. **None are vectorized.** Chunking 1M documents serially is single-threaded Python and slow.

Lake4Rag's `PolarsProcessor` runs chunking inside a Polars `LazyFrame` plan, executed by the Rust engine across all cores — typically 10–100× faster on a multi-core machine.

---

## 5. Embedding integration

LlamaIndex integrates with ~25 embedding providers (OpenAI, Voyage, Cohere, HuggingFace, Bedrock, Vertex, Mistral, Ollama, fastembed, …) via small adapter packages (`llama-index-embeddings-*`). Embeddings are computed per-node in Python loops, with **per-provider** batching logic. There is no central retry / cost-tracking / batching layer.

Lake4Rag's `Embedder` base class enforces:

- Batched calls with configurable `batch_size`.
- `tenacity`-driven exponential backoff with jitter.
- Per-run cost estimation (via `embedder.cost`).
- Skipping based on `(chunk_id, content_hash)` already present in Gold — embeddings are **never** recomputed for unchanged chunks.

---

## 6. Vector DB integration

This is LlamaIndex's strongest dimension. It supports **40+ vector stores** out of the box, including Pinecone, Weaviate, Qdrant, Milvus, Chroma, FAISS, pgvector, Redis, Mongo Atlas, Azure AI Search, Vespa, LanceDB, Marqo, DocArray, Tair, … most as separate `llama-index-vector-stores-*` packages.

Lake4Rag deliberately ships fewer first-party sinks (pgvector, MongoDB, Qdrant, Milvus, Pinecone, NativeLake, InMemory) **but** any sink can be added in ~50 lines via the `BaseSink` contract. The intent is different: in Lake4Rag, the sink is a *materialised view* of the Gold Delta table — losing the sink is recoverable. In LlamaIndex, the vector store *is* the index.

---

## 7. State management & incremental updates *(the key question)*

| Question | LlamaIndex | Lake4Rag |
|---|---|---|
| Where does "what I've already indexed" live? | `DocumentStore` (KV map of doc hashes) | Delta Lake `_delta_log/` (transaction log) |
| Can I detect deletes from a source folder? | Yes, via `UPSERTS_AND_DELETE` (full diff of input vs. docstore) | Yes, via content-hash MERGE + cascading delete propagated through CDF |
| Can I re-embed only chunks that changed inside an unchanged document? | No. A document re-emits all child nodes. | Yes. Chunk-level `content_hash` keeps unchanged chunks. |
| Can I serve multiple downstream vector DBs from a single source-of-truth, each at its own cadence? | No. The vector store *is* the source of truth. | Yes. Each sink keeps an independent Delta version checkpoint. |
| Time-travel: "what did the corpus look like last Tuesday?" | No. | Yes. Delta `VERSION AS OF` / timestamp travel. |
| Schema evolution / column adds without rewriting history? | No. | Yes. Delta schema evolution. |
| Atomic, ACID writes on S3 / ADLS / GCS? | Depends on the vector store. | Yes, guaranteed by Delta on any object store. |

LlamaIndex's incremental sync **works for moderate corpora** (tens of thousands of docs) where you can keep a `DocumentStore` in Redis and trust your producer not to lose track. It does *not* give you a versioned, auditable, replayable corpus — and re-running `pipeline.run(documents=...)` still requires you to enumerate every input document each time so the `UPSERTS_AND_DELETE` diff can be computed.

---

## 8. Storage abstraction

| Concern | LlamaIndex | Lake4Rag |
|---|---|---|
| Open table format | None. Raw JSON / Redis / Mongo for state; native format for the vector store. | **Delta Lake** (default) via `delta-rs`, Iceberg on roadmap. |
| Compute/storage separation | Partial — vector store is external, but state stores often live alongside compute. | Yes — Bronze/Silver/Gold tables live in *your* bucket; the framework is just compute. |
| Multi-tenant / multi-pipeline on the same data | Awkward. | Natural — every pipeline is just a write to Delta. |
| Lakehouse-native? | No. | Yes. |

LlamaIndex has no notion of a *lakehouse*; persistence is "pickle a few stores to disk or to a KV database". The corpus is not a first-class data product.

---

## 9. Performance characteristics

LlamaIndex is single-threaded Python by default. Performance work in 2025-2026 has focused on:

- Async ingestion (`pipeline.arun(...)`) for I/O-bound steps.
- `num_workers` parameter for parallel transformations (uses `multiprocessing`).
- Caching of intermediate transformation results in the docstore.

A real-world ingestion of 100k PDFs with `SentenceSplitter + OpenAIEmbedding` is dominated by:

1. Sequential PDF parsing.
2. Per-chunk Python loops in `SentenceSplitter`.
3. Round-trip latency to the embedding API (helped by batching).

On a single VM, Lake4Rag finishes the *chunking* step in seconds (Polars/Arrow, all cores) where LlamaIndex takes minutes; the embedding step is bounded by the provider in both cases.

---

## 10. Strengths

- **Breadth of integrations** — 40+ vector stores, 25+ embedders, 20+ LLM providers, 100+ readers.
- **Rich query-time abstractions** — sub-question query engines, query pipelines, agents, multi-modal indices.
- **Excellent docs and community** — biggest single RAG community in 2026.
- **LlamaCloud / LlamaParse** for managed parsing and storage if you don't want to self-host.
- Active research collaboration (RAGAS, RAGFlow integrations, multi-modal RAG papers).

---

## 11. Weaknesses (especially at enterprise scale)

- **No versioning, no time-travel, no CDF.** Audits ("which corpus version produced this answer?") require building this yourself.
- **Single-machine Python** — fine for 10⁴ docs, painful at 10⁶, prohibitive at 10⁸.
- **DocumentStore is a bottleneck** — every incremental run must read every existing hash; on Redis at 10M+ docs this becomes the dominant cost.
- **No DataFrame escape hatch** — you cannot drop into Polars or DuckDB to do an analytics-style join on the corpus. Everything is `List[Node]`.
- **Vector store as state** — if you switch from Pinecone to Qdrant you re-embed everything, because there is no "Gold table" to re-materialise from.
- **No first-class lakehouse story** — no Delta, no Iceberg, no Parquet-on-S3 with `MERGE INTO`. The closest you get is "write nodes to a JSON file".
- **Heavy dependency tree** — a single `pip install llama-index` pulls dozens of transitive packages; lock-in via opinionated abstractions.
- **API churn.** Major breaking changes between v0.9 → v0.10 → v0.11 → v0.14, with import paths reshuffled multiple times.

---

## 12. The GAP that Lake4Rag fills

LlamaIndex stops at *"call the embedding API and shove vectors into a database"*. Lake4Rag picks up where that stops:

| Need at enterprise scale | LlamaIndex answer | Lake4Rag answer |
|---|---|---|
| "Only re-embed changed paragraphs of a 500-page contract" | Re-embeds whole doc | Per-chunk `content_hash` skip |
| "Show me the corpus as of yesterday for audit" | Not supported | Delta time-travel |
| "Sync to Pinecone *and* pgvector, but Pinecone is down today" | Manual | Independent per-sink CDF checkpoints |
| "Migrate from Mongo Vector Search to Milvus without re-embedding" | Re-embed everything | Replay Gold → new sink (zero embedding cost) |
| "10 million documents on S3, no Spark cluster" | Long ingestion job | Polars + delta-rs, finishes in minutes |
| "GDPR right-to-erasure on a single doc, propagated everywhere" | Manual delete on every store | Cascade-delete via Delta CDF |
| "Composable: another pipeline reads our chunks" | Awkward (read JSON?) | Point a second pipeline at our Gold table |

You can plug LlamaIndex *on top of* Lake4Rag: use Lake4Rag for ingestion + state + Gold table, then build LlamaIndex's `QueryEngine` against any vector sink Lake4Rag populated. The two are complementary, not competitive — Lake4Rag fills the *data-engineering* hole that LlamaIndex deliberately leaves open.

---

## 13. Code example: same task, both frameworks

### LlamaIndex (current best practice)

```python
from llama_index.core import Document, StorageContext
from llama_index.core.ingestion import IngestionPipeline, DocstoreStrategy
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client

client = qdrant_client.QdrantClient(":memory:")
vector_store = QdrantVectorStore(client=client, collection_name="legal")

pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=512), OpenAIEmbedding()],
    docstore=SimpleDocumentStore.from_persist_dir("./state"),
    vector_store=vector_store,
    docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
)

docs = SimpleDirectoryReader("./crawled").load_data()
pipeline.run(documents=docs)
pipeline.persist("./state")
```

### Lake4Rag (equivalent)

```python
from lake4rag import RAGPipeline, PolarsProcessor, OpenAIEmbedder, QdrantSink

pipeline = (
    RAGPipeline(storage_uri="s3://my-lake/legal/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
    .with_embedder(OpenAIEmbedder(model="text-embedding-3-small", batch_size=256))
    .with_sink(QdrantSink(url="https://my-cluster", collection="legal"))
)
pipeline.run_incremental_sync(source="./crawled/")
```

The Lake4Rag version is shorter, persists state in your S3 bucket (not on local disk), survives multi-host orchestration, and can replay history.

---

## 14. When LlamaIndex is the right tool (and when it isn't)

✅ **Use LlamaIndex when**

- Your corpus is < 100k documents and lives on one machine.
- You need rich query-time orchestration (sub-questions, agents, multi-modal retrievers).
- You want the largest integration ecosystem for vector stores / LLMs.
- You don't need versioning, time-travel, or independent multi-sink replay.

✅ **Use Lake4Rag when**

- You need a versioned, auditable corpus on object storage.
- You want incremental sync at the *chunk* level, not just the document level.
- You serve multiple downstream vector DBs from one source of truth.
- You operate at 10⁶+ docs and care about the CPU cost of every full re-index.
- You're already on a lakehouse (Databricks / Microsoft Fabric / ADLS / S3) and want RAG to live there too.

✅ **Use both when**

- Lake4Rag owns ingestion + state + Gold.
- LlamaIndex owns query-time retrieval, ranking, and agents on top of the sink Lake4Rag populates.

---

## 18. Migration sketch: from a LlamaIndex `IngestionPipeline` to Lake4Rag

If a team has an existing LlamaIndex ingest in production and wants to move the *state* layer onto Lake4Rag without touching the LlamaIndex query side, the migration is mechanical:

```python
from lake4rag import RAGPipeline, PolarsProcessor, OpenAIEmbedder, QdrantSink

lake_pipe = (
    RAGPipeline(storage_uri="s3://my-lake/legal/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
    .with_embedder(OpenAIEmbedder(model="text-embedding-3-small", batch_size=256))
    .with_sink(QdrantSink(url="https://my-qdrant", collection="legal"))
)
lake_pipe.run_incremental_sync(source="s3://raw/legal/")

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client
client = qdrant_client.QdrantClient(url="https://my-qdrant")
vs = QdrantVectorStore(client=client, collection_name="legal")
index = VectorStoreIndex.from_vector_store(vector_store=vs)
qe = index.as_query_engine()
print(qe.query("Điều 36 quy định gì về thời hạn hợp đồng?"))
```

The migration pattern is: **same vector collection, two writers retired, one writer added**. The LlamaIndex query side is untouched. Net change: incremental cost drops, audit/replay become possible.

---

## References

- LlamaIndex GitHub — <https://github.com/run-llama/llama_index>
- v0.14.16 release notes — <https://github.com/run-llama/llama_index/releases/tag/v0.14.16>
- Ingestion API reference — <https://developers.llamaindex.ai/python/framework-api-reference/ingestion/>
- DocstoreStrategy enum — <https://developers.llamaindex.ai/typescript/framework-api-reference/enumerations/docstorestrategy/>
- Storage customization — <https://developers.llamaindex.ai/python/framework/module_guides/storing/customization/>
- DocumentStore API — <https://developers.llamaindex.ai/python/framework-api-reference/storage/docstore/>
- "Introduced upserts and delete in ingestion pipeline" PR #9643 — <https://github.com/run-llama/llama_index/pull/9643>
- Bug #20823 (DocstoreStrategy override) — <https://github.com/run-llama/llama_index/issues/20823>
- Document Management Pipeline example — <https://llamaindexxx.readthedocs.io/en/latest/examples/ingestion/document_management_pipeline.html>
