# Haystack (deepset) — Competitive Analysis vs. Lake4Rag

> **Bottom line up front.** Haystack 2.x is the most *production-NLP-engineering-flavoured* of the major RAG frameworks: a typed, directed-multigraph pipeline DSL that explicitly separates indexing and querying. Its `DocumentStore` abstraction handles dedup via three duplicate policies (SKIP / OVERWRITE / FAIL). But — like LangChain and LlamaIndex — its state lives **inside the chosen DocumentStore**, not in a versioned lakehouse. There is no Delta/Iceberg backend, no Change Data Feed, no time-travel, and the corpus cannot be re-materialised from a separate Source of Truth. Lake4Rag is what sits *under* a Haystack pipeline at enterprise scale.

---

## 1. What it is

Haystack is an open-source Python framework from [deepset](https://www.deepset.ai/) (Berlin) for production-grade LLM and information-retrieval applications. Haystack 2.x (released 2024, GA'd through 2025) is a full rewrite of Haystack 1.x: cleaner component model, explicit pipeline schemas, much better typing and async support, agentic workflows in v2.27.

| Attribute | Value |
|---|---|
| Repository | <https://github.com/deepset-ai/haystack> |
| Latest version | **v2.27.0** (released 1 April 2026) |
| GitHub stars | ~24.8k |
| License | Apache 2.0 |
| Primary language | Python 3.9+ |
| Backing company | deepset GmbH (commercial: deepset Cloud, deepset Studio) |

Sources: [Haystack GitHub](https://github.com/deepset-ai/haystack), [v2.27.0 release notes](https://github.com/deepset-ai/haystack/releases/tag/v2.27.0), [Pipelines docs](https://docs.haystack.deepset.ai/docs/2.27/pipelines).

---

## 2. Architecture overview

Haystack 2.x is built around two first-class concepts:

```
┌─────────────────────────────────────────────────────────────┐
│                       Pipeline (DAG)                          │
│                                                              │
│  ┌────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐  │
│  │ Reader │─►│  Splitter  │─►│ Embedder   │─►│  Writer    │  │
│  │ (File  │  │ (Document- │  │            │  │            │  │
│  │ Loader)│  │  Splitter) │  │            │  │            │  │
│  └────────┘  └────────────┘  └────────────┘  └─────┬──────┘  │
│                                                    │         │
│  ┌──────────────────────────────────────────────────┴─────┐  │
│  │           DocumentStore (pluggable)                     │  │
│  │ InMemory / Elasticsearch / OpenSearch / Weaviate /     │  │
│  │ Qdrant / Milvus / Chroma / pgvector / Pinecone / …     │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

- **Components** — Python classes with `@component` decorator; inputs and outputs are typed via Pydantic-like schemas.
- **Pipelines** — directed multigraphs (can branch, loop, run concurrently). Two flavours: synchronous `Pipeline` and `AsyncPipeline`.
- **DocumentStores** — abstractions over a backing store; the source of truth for the indexed corpus.

A typical RAG deployment has **two pipelines**: one for *indexing* (loader → splitter → embedder → writer) and one for *querying* (text embedder → retriever → ranker → prompt builder → LLM).

---

## 3. Document ingestion pipeline

```python
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter, DocumentCleaner
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

store = QdrantDocumentStore(url="https://my-qdrant", index="legal", embedding_dim=768)

indexing = Pipeline()
indexing.add_component("converter", PyPDFToDocument())
indexing.add_component("cleaner",   DocumentCleaner())
indexing.add_component("splitter",  DocumentSplitter(split_by="sentence",
                                                     split_length=10, split_overlap=2))
indexing.add_component("embedder",  SentenceTransformersDocumentEmbedder(
                                        model="sentence-transformers/all-MiniLM-L6-v2"))
indexing.add_component("writer",    DocumentWriter(document_store=store,
                                                   policy=DuplicatePolicy.OVERWRITE))

indexing.connect("converter.documents", "cleaner.documents")
indexing.connect("cleaner.documents",   "splitter.documents")
indexing.connect("splitter.documents",  "embedder.documents")
indexing.connect("embedder.documents",  "writer.documents")

indexing.run({"converter": {"sources": ["./contracts/2026.pdf"]}})
```

The pipeline is **explicit**: every connection is typed and validated at construction time.

---

## 4. Chunking strategies

Haystack ships fewer chunker variants than LangChain or LlamaIndex, but they are well-thought-out:

- **`DocumentSplitter`** — splits by `word`, `sentence`, `passage`, `line`, `page`. Supports `split_overlap` and `split_threshold`.
- **`RecursiveDocumentSplitter`** — recursive with separator priority list.
- **`HierarchicalDocumentSplitter`** — produces parent/child documents.
- **`NLTKDocumentSplitter`**, **`SemanticDocumentSplitter`** (community integrations).
- **`DocumentCleaner`** — regex-based normalization, unicode fixes, repeated-substring removal.

All operate row-by-row on `List[Document]`. No vectorised path, no DataFrame story.

Source: [Document Splitter docs](https://docs.haystack.deepset.ai/docs/documentsplitter).

---

## 5. Embedding integration

Haystack has two embedder roles, which is unusual and useful:

- `*TextEmbedder` — embeds a single query string (used in query pipeline).
- `*DocumentEmbedder` — embeds the contents of a list of `Document` objects (used in indexing pipeline).

Integrations: SentenceTransformers (local), OpenAI, Cohere, Voyage, Mistral, Ollama, AWS Bedrock, Vertex, Jina, Nvidia NIM, HuggingFace TEI, FastEmbed, vLLM. Most are in the [`deepset-ai/haystack-core-integrations`](https://github.com/deepset-ai/haystack-core-integrations) monorepo.

Batching is per-embedder; there is no central retry/cost layer (compare LangChain — same gap).

---

## 6. Vector DB integration

Haystack DocumentStores in v2.27 include first- or community-supported backends for:

- Elasticsearch, OpenSearch (the original Haystack 1.x sweet spot)
- Qdrant, Milvus, Pinecone, Weaviate, Chroma
- pgvector (Postgres), AstraDB, MongoDB Atlas, Snowflake
- Azure AI Search, AWS OpenSearch
- InMemoryDocumentStore (for tests / dev)

The DocumentStore interface is uniform: `write_documents`, `delete_documents`, `count_documents`, `filter_documents`. v2.27 added richer filter/count utilities to `InMemoryDocumentStore` to ease prototyping.

---

## 7. State management & incremental updates *(the key question)*

This is where Haystack is *least differentiated* among the major frameworks — and where Lake4Rag has the biggest advantage.

### What Haystack offers

- **`DuplicatePolicy`** on `DocumentWriter`:

  | Policy | Effect |
  |---|---|
  | `SKIP` | If a doc with the same ID exists, do nothing. |
  | `OVERWRITE` | If exists, replace. |
  | `FAIL` | Raise on duplicate. |
  | `NONE` *(default)* | Delegate to the DocumentStore's default. |

- **Document IDs** auto-generated from a hash of content + metadata if not supplied. So identical content yields identical IDs, which gives you naive dedup for free.

- **`count_documents`**, **`filter_documents`**, **`delete_documents`** — basic CRUD over the store.

### What Haystack does *not* offer

- No `RecordManager`-equivalent for tracking source-id → hashes.
- No `IngestionPipeline.run_incremental_sync()` analogue. To do incremental sync you either:
  - Set `DuplicatePolicy.OVERWRITE` and re-run the full pipeline (wasteful re-embedding).
  - Roll your own diffing on top of the DocumentStore's `filter_documents`.
- No CDF or change-stream out of the box.
- No notion of multiple downstream sinks fed from a single source-of-truth.
- No time-travel.
- No chunk-level vs. document-level reasoning — every `Document` is a leaf node.

A real Haystack production deployment for "keep a vector DB in sync with a folder of PDFs" usually ends up writing a custom component that:

1. Reads `source` field of every doc in the store.
2. Lists the current files in the source folder.
3. Computes a Python-side set diff.
4. Deletes from the store + inserts new docs with `OVERWRITE`.

That custom component is precisely what Lake4Rag bakes into `run_incremental_sync(source=...)`, but does it transactionally on a Delta table instead of by Python diff.

Source: [DocumentStore docs](https://docs.haystack.deepset.ai/docs/document-store), [DocumentWriter API](https://docs.haystack.deepset.ai/reference/document-writers-api), [Pull #1088 — duplicate options](https://github.com/deepset-ai/haystack/pull/1088).

---

## 8. Storage abstraction

| Concern | Haystack 2.x | Lake4Rag |
|---|---|---|
| Where does the corpus live? | "Inside the DocumentStore" (Elasticsearch, Qdrant, …) | Bronze/Silver/Gold Delta tables in your bucket |
| Lakehouse-native? | No | Yes |
| Multi-sink mirroring | Not native; would require a custom writer per sink | Native; one Gold table, many sinks |
| Audit trail | Whatever your DocumentStore offers (varies wildly) | Delta `_delta_log` per layer |
| ACID on object storage | Depends on the store | Always (Delta on S3/ADLS/GCS) |
| Schema evolution | Manual reindex | Delta column adds |
| Time-travel | Depends on store (Elasticsearch has snapshots; most don't) | Native |

Haystack has *no Delta integration* in 2026. The closest you get is the [Snowflake DocumentStore](https://github.com/deepset-ai/haystack-core-integrations/tree/main/integrations/snowflake), which can read from Snowflake's external tables on object storage — but it is a *reader*, not a versioned write target.

---

## 9. Pipeline architecture: what Haystack does well

Haystack's pipeline graph is genuinely the cleanest in the space:

- **Strict typing** — Pydantic-style schemas at every connection.
- **Branching and conditional routing** — components can have multiple outputs (e.g. `output_for_match` / `output_for_no_match`).
- **Loops** — agentic workflows with bounded iteration.
- **Parallelism** — `AsyncPipeline` runs independent branches concurrently.
- **YAML serialization** — pipelines round-trip to YAML for ops review, deploy, audit.

This is *better* than LangChain Expression Language for pipeline visualization and review. It's *roughly equivalent* to Lake4Rag's YAML config in spirit (both let ops eyeball pipeline structure), but Haystack supports arbitrary DAGs while Lake4Rag is a linear ingest pipeline.

```yaml
# Haystack pipeline.yaml (excerpt)
components:
  converter:
    type: haystack.components.converters.PyPDFToDocument
  splitter:
    type: haystack.components.preprocessors.DocumentSplitter
    init_parameters: { split_by: sentence, split_length: 10, split_overlap: 2 }
  embedder:
    type: haystack.components.embedders.SentenceTransformersDocumentEmbedder
    init_parameters: { model: sentence-transformers/all-MiniLM-L6-v2 }
  writer:
    type: haystack.components.writers.DocumentWriter
    init_parameters: { policy: OVERWRITE }
connections:
- sender: converter.documents
  receiver: splitter.documents
- sender: splitter.documents
  receiver: embedder.documents
- sender: embedder.documents
  receiver: writer.documents
```

---

## 10. Performance characteristics

- Single-threaded Python for splitters, cleaners, joiners.
- AsyncPipeline parallelises *across components* but not *within* a component.
- DocumentStore writes batched in 100-1000 chunks; round-trip latency dominates at small batch sizes.
- Large-scale indexing typically distributed via Kubernetes Jobs (one pipeline per shard) — there is no built-in "Spark mode".

Haystack's documented performance ceiling on a single VM is in the millions-of-docs range for indexing; beyond that, deepset Cloud or hand-rolled sharding is the answer. Lake4Rag's vectorised Polars pipeline is materially faster on the same hardware.

---

## 11. Strengths

- **Cleanest production pipeline DSL** in any major RAG framework — explicit, typed, visualizable.
- **Strong NLP heritage** — deepset built question-answering systems before "RAG" was a buzzword. Retrieval, ranking, reading comprehension all first-class.
- **Excellent agent support** in v2.27 with `Agent` + tool components.
- **Mature observability** via OpenTelemetry hooks.
- **Apache 2.0 licensed**, just like Lake4Rag — safe for enterprise.
- **YAML pipelines** make ops/review/CI/CD pipelines tractable.

---

## 12. Weaknesses (especially at enterprise scale)

- **State lives in the DocumentStore.** Loss of the store = loss of the index, no replay.
- **No chunk-level incremental sync** — only document-level overwrite via `DuplicatePolicy`.
- **No lakehouse backend** — corpus is not a queryable data product.
- **No DataFrame processing** — splitting/cleaning happens row-by-row in Python.
- **No native multi-sink mirroring.**
- **Each DocumentStore re-implements semantics** — `filter_documents` behaves slightly differently across Qdrant, Elasticsearch, pgvector, … (Haystack tries hard to normalize but edge cases leak).
- **Index-pipeline ≠ query-pipeline** is conceptually clean but **doubles the surface area** you must maintain in production (two YAMLs, two deployments).
- **Heavy integrations matrix.** v2.27 has 80+ first-party + community integration packages; dependency hygiene matters.

Source: [`InMemoryDocumentStore` incremental indexing PR #7549](https://github.com/deepset-ai/haystack/pull/7549), [FAISS incremental update issue #5071](https://github.com/deepset-ai/haystack/issues/5071) — both illustrate that "incremental" in Haystack is *per-component* and *per-store*, not a first-class pipeline mode.

---

## 13. The GAP that Lake4Rag fills vs. the Medallion approach

Haystack's "indexing pipeline" is conceptually a one-shot ETL. Lake4Rag re-frames it as a **stateful, versioned data product**:

| Need | Haystack 2.x | Lake4Rag |
|---|---|---|
| Re-run indexing nightly without re-embedding unchanged content | `DuplicatePolicy.SKIP` works only if IDs are stable; chunk-level changes still re-embed | `content_hash` per chunk in Gold |
| "What was in the index at 2026-04-01 09:00?" | Not possible without external snapshots | `DeltaTable.load_as_version(...)` |
| Switch from Qdrant to Pinecone without re-running embedders | Re-run full indexing pipeline | Replay Gold → Pinecone sink (zero embed cost) |
| Mirror index to both Elasticsearch *and* Qdrant *and* InMemory for dev | Three separate writers + custom dedup | One Gold + three sinks |
| Detect that a source PDF was deleted from S3 | Custom component | Native MERGE + cascade-delete in Bronze |
| Run on a laptop without external services | InMemoryDocumentStore works, but loses state on restart | `file:///tmp/lake4rag` works exactly like S3 — Delta log is persistent |
| Compose: a separate analytics pipeline reads our chunks via SQL | Need to expose DocumentStore via custom API | Gold is just Parquet+Delta, queryable from DuckDB / Trino / Polars |

A Haystack 2.x indexing pipeline writing into a `DocumentWriter(policy=OVERWRITE)` against Lake4Rag's `NativeLakeSink` would actually be a *great* combo — Haystack does the typed pipeline orchestration; Lake4Rag does the lakehouse persistence. (Today this requires a small adapter: write a Haystack `DocumentStore` that delegates to a Lake4Rag pipeline. About 100 lines.)

---

## 14. Code comparison

### Haystack — full incremental rerun

```python
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
import glob

store = QdrantDocumentStore(url="https://my-qdrant", index="legal", embedding_dim=1536)

pipe = Pipeline()
pipe.add_component("conv",  PyPDFToDocument())
pipe.add_component("split", DocumentSplitter(split_by="sentence",
                                             split_length=10, split_overlap=2))
pipe.add_component("embed", OpenAIDocumentEmbedder())
pipe.add_component("write", DocumentWriter(document_store=store,
                                           policy=DuplicatePolicy.OVERWRITE))
pipe.connect("conv.documents",  "split.documents")
pipe.connect("split.documents", "embed.documents")
pipe.connect("embed.documents", "write.documents")

pipe.run({"conv": {"sources": glob.glob("./contracts/*.pdf")}})
```

This re-reads, re-splits, **and re-embeds** every file every run. The `OVERWRITE` policy avoids duplicate rows but does not avoid the embedding API spend.

### Lake4Rag — true incremental

```python
from lake4rag import RAGPipeline, PolarsProcessor, OpenAIEmbedder, QdrantSink

pipeline = (
    RAGPipeline(storage_uri="s3://my-lake/legal/")
    .with_processor(PolarsProcessor(chunk_size=512))
    .with_embedder(OpenAIEmbedder(model="text-embedding-3-small", batch_size=256))
    .with_sink(QdrantSink(url="https://my-qdrant", collection="legal"))
)
pipeline.run_incremental_sync(source="./contracts/")
```

Subsequent runs hash files, skip identical Bronze rows, re-chunk *only* the docs whose hash changed, embed *only* the new/changed chunks, and emit the resulting CDF deltas to Qdrant.

---

## 15. When to choose which

✅ **Use Haystack when**

- You need a typed, branching pipeline DSL (conditional routing, loops, agents).
- You're building both indexing and query pipelines under one framework.
- You value pipeline-as-YAML for ops and CI/CD.
- Your corpus is moderate and stable; full reruns are acceptable.

✅ **Use Lake4Rag when**

- You need a versioned, auditable corpus on object storage.
- You serve multiple sinks from one source of truth.
- You operate at 10⁶+ docs and want chunk-level incremental sync.
- You care about cost — Lake4Rag avoids re-embedding unchanged content.

✅ **Use both when**

- Haystack owns query pipelines (retriever + ranker + reader + agent + LLM).
- Lake4Rag owns the indexing pipeline + Gold table + multi-sink fan-out.

---

## References

- Haystack GitHub — <https://github.com/deepset-ai/haystack>
- v2.27.0 release notes — <https://github.com/deepset-ai/haystack/releases/tag/v2.27.0>
- Pipelines documentation — <https://docs.haystack.deepset.ai/docs/2.27/pipelines>
- DocumentStore docs — <https://docs.haystack.deepset.ai/docs/document-store>
- DocumentWriter API — <https://docs.haystack.deepset.ai/reference/document-writers-api>
- DuplicatePolicy PR #1088 — <https://github.com/deepset-ai/haystack/pull/1088>
- InMemoryDocumentStore BM25 incremental — <https://github.com/deepset-ai/haystack/pull/7549>
- FAISS incremental edge case — <https://github.com/deepset-ai/haystack/issues/5071>
- Core integrations monorepo — <https://github.com/deepset-ai/haystack-core-integrations>
