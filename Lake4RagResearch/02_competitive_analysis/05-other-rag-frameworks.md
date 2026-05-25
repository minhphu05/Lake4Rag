# Survey of Other RAG Frameworks — Competitive Analysis vs. Lake4Rag

> **Scope.** Brief, honest summaries (50–150 lines each) of the second-tier (in star count or scope) but operationally important RAG frameworks and pipeline tools in late 2025 / early 2026, with a recurring focus on three Lake4Rag questions:
>
> 1. Do they use a DataFrame engine (Polars / pandas / Arrow)?
> 2. Do they use an open table format (Delta Lake / Apache Iceberg / Hudi)?
> 3. Do they have stateful incremental sync at the chunk level?
>
> *Spoiler*: **almost nobody answers "yes" to all three**. Pathway answers yes to (1) and (3) on streams. Lake4Rag is the only framework in this survey that answers yes to all three for *batch + incremental* RAG.

---

## Table of contents

- [1. txtai (NeuML)](#1-txtai-neuml)
- [2. Pathway — streaming DataOps for RAG ⭐](#2-pathway--streaming-dataops-for-rag)
- [3. RAGFlow (InfiniFlow) ⭐](#3-ragflow-infiniflow)
- [4. Verba (Weaviate)](#4-verba-weaviate)
- [5. Cognita (TrueFoundry) — archived](#5-cognita-truefoundry--archived)
- [6. Vectara — managed RAG](#6-vectara--managed-rag)
- [7. DSPy (Stanford)](#7-dspy-stanford)
- [8. Modal & Inngest — compute orchestration](#8-modal--inngest--compute-orchestration)
- [9. Embedchain / mem0](#9-embedchain--mem0)
- [10. Khoj](#10-khoj)
- [11. Honourable mentions](#11-honourable-mentions)
- [12. Cross-cutting verdict](#12-cross-cutting-verdict)
- [References](#references)

---

## 1. txtai (NeuML)

- **Repo**: <https://github.com/neuml/txtai>
- **Latest**: v9.8.0 (29 April 2026); last push 5 May 2026
- **Stars**: ~12.5k
- **License**: Apache 2.0
- **Backing**: NeuML (small, independent, very prolific)

txtai is an "all-in-one embeddings database": vector indexes (dense + sparse), an embedded relational database, graph networks, and a workflow engine. It's the *closest* in spirit to Lake4Rag's "one tool for the whole RAG corpus" philosophy — except it tries to *be* the database rather than ride on a lakehouse.

```python
from txtai import Embeddings

emb = Embeddings({"path": "sentence-transformers/all-MiniLM-L6-v2",
                  "content": True, "sqlite": {"wal": True}})
emb.index([(0, "Quy định nghỉ phép năm 2026", None),
           (1, "Maternity leave policy", None)])
print(emb.search("annual leave", 3))
```

**Modules**: `ann` (FAISS/HNSWlib/Annoy/PGVector under the hood), `database` (SQLite/DuckDB/PostgreSQL), `embeddings`, `pipeline`, `scoring`, `vectors`, `workflow`, `graph`.

**State**: txtai has the cleanest persistence model of the small frameworks — `emb.save("/path")` and `emb.load("/path")` produce a directory of files that round-trip. But the format is **proprietary** (not Parquet, not Delta), so external tools can't query it; and there is no `MERGE` / CDF / time-travel concept. Re-indexing a corpus generally means rebuilding.

**Lake4Rag delta**:

| Question | txtai | Lake4Rag |
|---|---|---|
| DataFrame engine? | No (Python loops, NumPy) | Yes (Polars) |
| Open table format? | No (custom Sqlite/FAISS layout) | Yes (Delta) |
| Chunk-level incremental? | No (`emb.upsert` is full re-index) | Yes |
| Compute / storage split? | No (storage is internal) | Yes |

**Strengths**: tiny dependency footprint, batteries-included (LLM pipelines, MCP server, JS/Java/Rust/Go bindings), excellent for self-contained semantic search appliances.

**Weakness for enterprise RAG**: not a lakehouse; not designed for "ten teams reading from one corpus, each writing into a different sink".

---

## 2. Pathway — streaming DataOps for RAG ⭐

- **Repo**: <https://github.com/pathwaycom/pathway>
- **Latest**: v0.29.1 (April 2026); v0.30.0 in progress on `main`
- **Stars**: ~25k (one of the fastest-growing in 2025)
- **License**: Pathway BSL (free for production up to a threshold)
- **Backing**: Pathway (commercial: Pathway Scale / Enterprise)

**This is the most architecturally similar framework to Lake4Rag in the entire survey.**

Pathway is a Python ETL/streaming framework with a **Rust engine** built on **Differential Dataflow**. It treats batch and stream uniformly, supports incremental computation natively (re-running a query updates only the rows that depend on changed inputs), and ships a **Live Document Indexing template for RAG**.

```python
import pathway as pw
from pathway.xpacks.llm.vector_store import VectorStoreServer
from pathway.xpacks.llm.embedders import OpenAIEmbedder
from pathway.xpacks.llm.parsers import ParseUnstructured
from pathway.xpacks.llm.splitters import TokenCountSplitter

docs = pw.io.s3.read("s3://my-bucket/contracts/", mode="streaming",
                     with_metadata=True, format="binary")

vs = VectorStoreServer(
    docs,
    parser=ParseUnstructured(),
    splitter=TokenCountSplitter(max_tokens=400),
    embedder=OpenAIEmbedder(model="text-embedding-3-small"),
)
vs.run_server(host="0.0.0.0", port=8765)
```

**Key strengths vs. Lake4Rag**:

- **True streaming**: Pathway re-indexes only the chunks whose input data has changed, *automatically*, because Differential Dataflow tracks input dependencies. This is **chunk-level incremental sync** — same goal as Lake4Rag, different mechanism.
- **CDC-aware connectors** (v0.30): MongoDB change streams, PostgreSQL WAL, MS SQL CDC, Iceberg streaming reads, Delta Lake reads with `TableOptimizer`.
- **350+ connectors**.
- **One engine for batch and stream**.

**Key weaknesses vs. Lake4Rag**:

- **License**: Pathway is **BSL** (Business Source License), not Apache 2.0. It converts to Apache 2.0 after 4 years, but the *current* version is restricted for some commercial uses. Lake4Rag is Apache 2.0 today.
- **No first-class Delta/Iceberg state.** Pathway can *read* from Delta/Iceberg (Iceberg connector is in Scale/Enterprise tier only), but its in-memory differential dataflow graph is the source of truth. Restart = replay from sources. Lake4Rag's Delta tables *are* the source of truth.
- **Vector store is internal**, served via HTTP from the Pathway process. To use an external Pinecone/Qdrant/etc, you write a custom sink. Lake4Rag ships 6+ sinks plus NativeLake.
- **Long-running process model**: Pathway is "always-on" — it runs as a server that streams. Lake4Rag is a batch-incremental library (Airflow/Dagster-friendly). These suit different ops cultures.
- **Resource cost**: A streaming engine running 24/7 is more expensive than a nightly Lake4Rag cron at moderate ingest rates.

**Lake4Rag delta**:

| Question | Pathway | Lake4Rag |
|---|---|---|
| DataFrame engine? | Yes (its own typed table abstraction; Polars-like but Pathway-native) | Yes (Polars) |
| Open table format? | Reads Delta/Iceberg; state lives in Pathway, not in a table | Writes Delta as state |
| Chunk-level incremental? | Yes (Differential Dataflow) | Yes (content hash + CDF) |
| Apache 2.0? | No (BSL) | Yes |
| Stateless restart from object store? | Replay from source | Yes, state *is* the bucket |

**Recommendation**: If your RAG corpus is **truly streaming** (Kafka, change streams, sub-second SLAs) and you can live with BSL, Pathway is excellent. If your corpus is batch-incremental (nightly / hourly cron) and you want Apache 2.0 + queryable Delta tables, Lake4Rag is the closer fit. **They are not mutually exclusive** — a Pathway frontend that lands events in Delta, with Lake4Rag downstream for chunking + embedding + sinks, is a valid topology.

---

## 3. RAGFlow (InfiniFlow) ⭐

- **Repo**: <https://github.com/infiniflow/ragflow>
- **Stars**: ~80k (one of the largest RAG repos by stars in 2026)
- **License**: Apache 2.0
- **Backing**: InfiniFlow (China-based, also build the Infinity vector DB)

RAGFlow is a **full-stack RAG application** with a UI, not a library. It packages:

- A web UI with file upload, knowledge base management, chat playground.
- A backend (Python API server + Go admin server) with Docker Compose orchestration.
- A task executor backed by Redis queues for async ingestion.
- **Deep document understanding**: layout-aware parsing, OCR, table structure recognition.
- Template-based chunking with visual preview ("show me what each chunk looks like before I embed").
- Built-in connection to a graph database (Neo4j or built-in) for knowledge-graph RAG.

```bash
docker compose up
# then open http://localhost
```

**Architecture**: microservices via Docker Compose — API server, task executor, admin server (Go), Redis, MySQL, ElasticSearch / Infinity. Heavy.

**State**: RAGFlow stores corpus state in **MySQL + ElasticSearch + Infinity**, not in a lakehouse. Tables for `knowledge_base`, `document`, `chunk`. Incremental re-ingest is per-document; chunk-level deduplication relies on UUIDs assigned at chunk time.

**Lake4Rag delta**:

| Question | RAGFlow | Lake4Rag |
|---|---|---|
| DataFrame engine? | No | Yes |
| Open table format? | No (MySQL + ES) | Yes (Delta) |
| Chunk-level incremental? | Per-doc; chunk dedup is UUID-based | Yes |
| Form factor | Full application (UI + backend + executor) | Library |
| JVM-free? | Yes | Yes |
| Bring-your-own-storage? | No (data lives in RAGFlow's databases) | Yes (your bucket) |

**Strengths**: best out-of-the-box UX for non-developers, excellent table extraction via deep models, citation-grade retrieval ("show me the source paragraph"), large user base.

**Weaknesses for the Lake4Rag persona**: RAGFlow is an *application*; you don't embed it in your data platform. Lake4Rag is a *library* you embed in Airflow / Dagster / Databricks / a notebook. RAGFlow stores your corpus inside its own database stack; Lake4Rag stores it in your bucket.

If you want a turnkey internal RAG portal, RAGFlow is great. If you want RAG as a *data product* the rest of your platform can consume, Lake4Rag.

---

## 4. Verba (Weaviate)

- **Repo**: <https://github.com/weaviate/Verba>
- **Latest**: v2.1.3 (July 2025)
- **Stars**: ~7.6k
- **License**: BSD 3-Clause
- **Backing**: Weaviate (the vector DB company)

Verba is "the Golden RAGtriever" — a polished open-source RAG chatbot UI on top of **Weaviate** specifically. It supports local LLMs (Ollama, HuggingFace) and SaaS LLMs (OpenAI, Anthropic, Cohere). Installed via `pip install goldenverba`.

**Architecture**: Python FastAPI backend + Next.js frontend. Single-vendor: the index *must* be Weaviate.

**State**: lives entirely in Weaviate. Re-import = full re-embed (with `Skip` option to deduplicate by UUID).

**Lake4Rag delta**:

| Question | Verba | Lake4Rag |
|---|---|---|
| DataFrame engine? | No | Yes |
| Open table format? | No | Yes |
| Chunk-level incremental? | No | Yes |
| Vendor lock-in | Strong (Weaviate) | None (sink-pluggable) |

**Verdict**: Verba is a *Weaviate demo elevated to a product*. Not in scope for enterprise data engineering, but a great showcase of what RAG UX can be.

---

## 5. Cognita (TrueFoundry) — archived

- **Repo**: <https://github.com/truefoundry/cognita>
- **Latest**: archived 13 March 2026
- **Stars**: ~4.4k
- **License**: Apache 2.0
- **Backing**: TrueFoundry (commercial ML platform)

Cognita was a modular, production-oriented RAG framework built on top of LangChain and LlamaIndex, with a no-code UI for production environments. It explicitly tried to fix the "LangChain code spaghetti in production" problem.

**Why it matters**: it was *trying* to do what Lake4Rag does — bring data-engineering discipline to RAG — and explicitly called out LangChain's production fragility. The **archive notice** is data: even with TrueFoundry's commercial backing, sustaining a separate RAG framework on top of LangChain+LlamaIndex was untenable. The lesson Lake4Rag draws: **don't be a wrapper**. Lake4Rag stands on Polars + delta-rs, not on LangChain/LlamaIndex.

**State**: per the README, used a `RecordManager`-style approach via LangChain's indexing API.

**Lake4Rag delta**:

| Question | Cognita | Lake4Rag |
|---|---|---|
| DataFrame engine? | No | Yes |
| Open table format? | No | Yes |
| Chunk-level incremental? | Via LangChain (doc-level) | Yes (chunk-level) |
| Actively maintained? | No (archived) | Yes |

---

## 6. Vectara — managed RAG

- **Site**: <https://www.vectara.com/>
- **Form factor**: SaaS (with on-prem / VPC for enterprise tier)
- **License**: Closed
- **Notable open-source artifacts**: HHEM (hallucination evaluation model, 5.5M+ downloads), Open RAG Eval

Vectara is the **commercial reference design** for "managed end-to-end RAG". It owns the parser, chunker, embedder (Boomerang), reranker (Slingshot), the LLM (Mockingbird), and the hallucination scorer (HHEM). You upload documents; you query; that's it.

**State**: fully managed. The customer never sees the corpus state.

**Pricing**: usage-based. Free tier exists; serious workloads start ~$1k/month and scale up.

**Lake4Rag delta**:

| Question | Vectara | Lake4Rag |
|---|---|---|
| DataFrame engine? | N/A (managed) | Yes |
| Open table format? | No | Yes |
| Chunk-level incremental? | Internal to Vectara | Yes (visible to you) |
| Bring-your-own-storage? | No | Yes |
| Open source? | No (HHEM is OSS, the platform is not) | Yes (Apache 2.0) |

**Verdict**: Vectara is for orgs that want RAG-as-a-service and don't want to own *any* of the pipeline. Lake4Rag is for orgs that want to own the pipeline, the storage, and the data residency. **Different markets**.

---

## 7. DSPy (Stanford)

- **Repo**: <https://github.com/stanfordnlp/dspy>
- **Latest**: v3.2.0 (April 2026)
- **Stars**: ~34.1k
- **License**: MIT
- **Backing**: Stanford NLP

DSPy is the **programming-not-prompting** framework. It is *adjacent* to RAG, not a RAG framework per se: it gives you composable modules (`dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, `dspy.Retrieve`) and **optimizers** (`MIPROv2`, `BootstrapFewShotWithRandomSearch`, …) that compile your program into optimized prompts and/or model weights against a labelled dataset.

```python
import dspy

class GenerateAnswer(dspy.Signature):
    """Answer questions about Vietnamese labor law."""
    context = dspy.InputField(desc="Relevant excerpts of Bộ luật Lao động.")
    question = dspy.InputField()
    answer = dspy.OutputField(desc="Cite article numbers.")

class RAG(dspy.Module):
    def __init__(self): self.retrieve = dspy.Retrieve(k=5); self.generate = dspy.ChainOfThought(GenerateAnswer)
    def forward(self, q): return self.generate(context=self.retrieve(q).passages, question=q)

# After collecting a labelled dev set:
compiled = dspy.MIPROv2(metric=is_correct).compile(RAG(), trainset=trainset)
```

**Where DSPy intersects with Lake4Rag**: nowhere directly. DSPy assumes a `Retrieve(k=...)` module backed by some vector store. **Lake4Rag-fed sinks satisfy that contract** — point `dspy.ColBERTv2` or a custom `dspy.Retrieve` at any Lake4Rag sink, and DSPy handles the LLM-side optimization while Lake4Rag handles the corpus-side data engineering.

**Lake4Rag delta**:

DSPy and Lake4Rag are **fully complementary**: one optimizes the LLM program; the other manages the data product. The recommended pairing for serious enterprise RAG is Lake4Rag *under* DSPy (or under LlamaIndex/LangChain query pipelines).

---

## 8. Modal & Inngest — compute orchestration

Neither is a RAG framework, but both are often used *as the runtime* for RAG pipelines, so they deserve a mention.

### Modal — <https://modal.com>

Serverless Python compute. You decorate functions with `@app.function(image=..., gpu="A100")` and Modal schedules them on-demand across thousands of containers. Excellent for embarrassingly parallel embedding jobs.

```python
import modal

app = modal.App("embed-job")

@app.function(image=modal.Image.debian_slim().pip_install("lake4rag[all]"))
def embed_batch(file_uris: list[str]):
    from lake4rag import RAGPipeline
    # … run a Lake4Rag pipeline over the batch
```

**Relationship to Lake4Rag**: Modal is a *deployment target*. Lake4Rag is JVM-free and starts in under a second, so it's a natural fit for Modal's "ephemeral container" model. Per-sink CDF checkpoints work fine across Modal containers (they're in your bucket).

### Inngest — <https://www.inngest.com>

Durable-execution event-driven function platform. You publish events (`{"event": "doc.uploaded", "data": {...}}`) and Inngest reliably runs registered functions with step-level retries.

```python
import inngest, lake4rag

@inngest_client.create_function(fn_id="ingest", trigger=inngest.TriggerEvent(event="doc.uploaded"))
async def ingest(ctx, step):
    await step.run("lake4rag", lambda: lake4rag.RAGPipeline(...).run_incremental_sync(...))
```

**Relationship to Lake4Rag**: Inngest is *orchestration*. Lake4Rag's idempotent `run_incremental_sync` is well-suited to Inngest's at-least-once retry semantics — re-running the same sync is a no-op if nothing changed.

---

## 9. Embedchain / mem0

- **Repo**: <https://github.com/mem0ai/mem0> (Embedchain merged into mem0)
- **Latest**: mem0 v2.0.0 (April 2026)
- **Stars**: ~53.4k (huge growth driven by mem0)
- **License**: Apache 2.0

Embedchain started as "the easiest way to add memory to your LLM app" — a one-liner over LangChain + a vector store. In 2025, the team pivoted: Embedchain is now a *component* of **mem0**, which has reframed itself from "RAG library" to **"universal memory layer for AI agents"**.

```python
from mem0 import Memory

m = Memory()
m.add("Pham likes the lights on red after 9pm", user_id="pham")
m.search("evening lighting preference", user_id="pham")
```

mem0's 2026 algorithm uses single-pass ADD-only extraction, entity linking across memories, multi-signal retrieval (semantic + BM25 + entity), and tops LoCoMo / LongMemEval benchmarks. The Embedchain pipeline still works for ingesting docs / PDFs / YouTube / Notion into a vector store.

**Lake4Rag delta**: mem0 is **agent memory** (small, conversational, per-user). Lake4Rag is **corpus memory** (millions of docs, shared, versioned). They are not competitors — a sophisticated agent could use both: mem0 for "what does this user prefer", Lake4Rag for "what does our corpus say".

---

## 10. Khoj

- **Repo**: <https://github.com/khoj-ai/khoj>
- **Latest**: v2.0.0-beta.26 (March 2026)
- **Stars**: ~34.4k
- **License**: AGPL-3.0
- **Form factor**: Personal AI second brain (desktop / browser / Obsidian / Emacs / WhatsApp / phone)

Khoj is a **personal RAG** application. It indexes your local docs (PDF, Markdown, Org, Word, Notion), runs hybrid search, supports 15+ LLM providers, and adds web search to ground answers. Ships clients for every place you read or write.

**State**: SQLite + a local embeddings index. Per-user, per-machine; not designed for multi-tenant or multi-user enterprise use.

**License**: **AGPL-3.0** — a real constraint for embedding inside proprietary products.

**Lake4Rag delta**: Khoj is a *consumer / prosumer* tool. Lake4Rag is an *infrastructure* library. They share zero design constraints.

---

## 11. Honourable mentions

| Tool | One-liner | OSS license | Open table format? | Chunk-level incremental? |
|---|---|---|---|---|
| **R2R** (SciPhi) | API-first RAG server with hybrid + graph search | Apache 2.0 | No | Doc-level |
| **GraphRAG** (Microsoft) | Knowledge-graph-augmented RAG over docs | MIT | No (uses Parquet) | No |
| **AutoRAG** | AutoML-style automatic RAG pipeline selection | Apache 2.0 | No | No |
| **Canopy** (Pinecone) | Pinecone-only chat engine | Apache 2.0 | No | No |
| **LightRAG** (HKU) | Lightweight graph-based RAG | MIT | No | No |
| **MindsDB Knowledge Bases** | SQL-native RAG via MindsDB | GPL-3.0 | No | Doc-level (via SQL) |
| **PrivateGPT** | Local-first RAG appliance | Apache 2.0 | No | No |
| **DocsGPT** | OSS RAG chatbot | MIT | No | No |
| **Quivr** | "Second-brain" RAG SaaS | Apache 2.0 | No | No |
| **R2R** | Production RAG server | Apache 2.0 | No | Doc-level |
| **CocoIndex** | Pipeline framework, Rust core, claims incremental | Apache 2.0 | No (custom) | Partial |
| **Bytewax** | Python streaming framework | Apache 2.0 | No | Pythonic streams |

None of these answer "yes" to the trio (DataFrame engine + open table format + chunk-level incremental).

---

## 12. Cross-cutting verdict

The survey makes Lake4Rag's positioning unusually clear:

| Capability | DataFrame engine | Open table format (Delta/Iceberg) | Chunk-level incremental sync | Apache 2.0 | OSS form factor |
|---|---|---|---|---|---|
| LlamaIndex | ❌ | ❌ | ❌ (doc-level) | ✅ MIT | Library |
| LangChain | ❌ | ❌ | ⚠️ (doc-level via RecordManager) | ✅ MIT | Library |
| Haystack | ❌ | ❌ | ⚠️ (duplicate policy) | ✅ Apache 2.0 | Library |
| Unstructured Ingest | ❌ | Sink only | ❌ | ✅ Apache 2.0 | Library + CLI |
| txtai | ❌ | ❌ | ❌ | ✅ Apache 2.0 | Library |
| **Pathway** | ✅ | Read-only | ✅ (streaming) | ❌ (BSL) | Server |
| RAGFlow | ❌ | ❌ | ❌ | ✅ Apache 2.0 | Application |
| Verba | ❌ | ❌ | ❌ | ✅ BSD-3 | Application |
| Cognita | ❌ | ❌ | ❌ | ✅ Apache 2.0 (archived) | Library |
| Vectara | N/A | ❌ | Internal | ❌ commercial | SaaS |
| DSPy | ❌ | N/A | N/A (not a RAG framework) | ✅ MIT | Library |
| Embedchain / mem0 | ❌ | ❌ | ❌ | ✅ Apache 2.0 | Library |
| Khoj | ❌ | ❌ | ❌ | ⚠️ AGPL-3 | Application |
| **Lake4Rag** | ✅ Polars | ✅ Delta (Iceberg roadmap) | ✅ (CDF + content_hash) | ✅ Apache 2.0 | Library |

**Lake4Rag is the only general-purpose, batch+incremental RAG framework that uses both a Rust DataFrame engine and an open lakehouse table format under an unrestricted Apache 2.0 license.** Pathway is the closest competitor (and a worthy one for *streaming* RAG), but it lives behind BSL and treats the in-memory differential dataflow graph — not a table on object storage — as the source of truth.

---

## References

- txtai — <https://github.com/neuml/txtai>; pipeline docs <https://neuml.github.io/txtai>
- Pathway — <https://github.com/pathwaycom/pathway>; RAG template <https://pathway.com/developers/templates/rag/template-demo-document-indexing>; Iceberg connector <https://pathway.com/developers/api-docs/pathway-io/iceberg>
- RAGFlow — <https://github.com/infiniflow/ragflow>; deep-dive Medium post <https://medium.com/@infiniflowai/ragflow-customizable-credible-explainable-rag-engine-based-on-document-structure-recognition-6a2a2369bd2a>
- Verba — <https://github.com/weaviate/Verba>
- Cognita — <https://github.com/truefoundry/cognita>
- Vectara — <https://www.vectara.com/>; HHEM <https://www.vectara.com/business/platform/vectara-for-evaluation>; Open RAG Eval <https://github.com/vectara/open-rag-eval>
- DSPy — <https://github.com/stanfordnlp/dspy>; <https://dspy.ai/>
- Modal — <https://modal.com/docs>
- Inngest — <https://www.inngest.com/docs>
- mem0 (Embedchain successor) — <https://github.com/mem0ai/mem0>
- Khoj — <https://github.com/khoj-ai/khoj>
- R2R — <https://github.com/SciPhi-AI/R2R>
- GraphRAG — <https://github.com/microsoft/graphrag>
- AutoRAG — <https://github.com/Marker-Inc-Korea/AutoRAG>
- LightRAG — <https://github.com/HKUDS/LightRAG>
- MindsDB Knowledge Bases — <https://docs.mindsdb.com/mindsdb_sql/knowledge_bases>
- Bytewax — <https://github.com/bytewax/bytewax>
