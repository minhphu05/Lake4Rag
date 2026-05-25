# Vector Database Sinks — Comparison Matrix

> Cross-cutting comparison of the nine candidate Vector DBs Lake4Rag will support
> via the `Sinks` module. Numbers are 2026-Q1/Q2 list prices and current public
> features; verify before quoting customers.
>
> **How to read the matrix.** "Native" means the operation is a single API call
> with first-class server-side semantics. "Emulated" means the sink layer must
> compose multiple calls (e.g. select + delete) to provide the operation.

---

## 1. License & Distribution

| DB | Server license | Python SDK license | Self-host? | Managed? | Embedded mode? |
|---|---|---|---|---|---|
| **pgvector** | PostgreSQL (BSD-style, OSI) | MIT | Yes | RDS / Supabase / Neon / Aurora / many | Yes (Postgres on disk) |
| **MongoDB Atlas** | SSPL (server) | Apache 2.0 (`pymongo`) | Yes (Enterprise / OSS w/o vector) | Atlas (vector GA) | No |
| **Milvus / Zilliz** | Apache 2.0 | Apache 2.0 | Yes | Zilliz Cloud | Yes (Milvus Lite) |
| **Qdrant** | Apache 2.0 | Apache 2.0 | Yes | Qdrant Cloud | Yes (`:memory:` / local path) |
| **Pinecone** | Proprietary | Apache 2.0 | **No** | Yes (only) | No |
| **Weaviate** | BSD 3-Clause | BSD 3-Clause | Yes | Weaviate Cloud | No |
| **Chroma** | Apache 2.0 | Apache 2.0 | Yes | Chroma Cloud | Yes (in-process / persistent) |
| **Elasticsearch** | ELv2 + SSPL (dual) | Apache 2.0 | Yes | Elastic Cloud | No |
| **Azure AI Search** | Proprietary | MIT | **No** | Yes (only, Azure) | No |

**Lake4Rag implication.** Pinecone and Azure AI Search are managed-only — flag this in docs so customers with sovereignty / on-prem requirements aren't surprised. Everything else is OSS-friendly enough for redistribution.

---

## 2. Data Plane Capabilities

| DB | Native UPSERT | Native DELETE BY ID | Native DELETE BY FILTER | Hybrid (sparse+dense) | Filterable metadata | Nested metadata |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **pgvector** | Yes (`ON CONFLICT DO UPDATE`) | Yes | Yes (SQL `WHERE`) | Yes (RRF + `tsvector`) | Yes (BTree, GIN, JSONB) | Yes (JSONB) |
| **MongoDB Atlas** | Yes (`UpdateOne(upsert=True)`) | Yes (`$in`) | Yes (any query) | Yes (`$rankFusion`) | Yes (declared filter fields) | Yes |
| **Milvus** | Yes (`upsert`) | Yes | Yes (`filter` DSL) | Yes (`hybrid_search`, RRF/Weighted) | Yes (scalar fields, INVERTED) | Yes (`enable_dynamic_field`) |
| **Qdrant** | Yes (`upsert`) | Yes | Yes (`FilterSelector`) | Yes (named vectors + RRF/DBSF) | Yes (payload + indexes) | Yes |
| **Pinecone** | Yes (id-based) | Yes | Partial (serverless region-dependent) | Yes (sparse+dense single record) | Yes | **No** (flat) |
| **Weaviate** | Yes (UUID-based replace/insert + dynamic batch) | Yes (`Filter.by_id`) | Yes (`delete_many(where=...)`) | Yes (`hybrid()` + alpha) | Yes | Yes (`OBJECT` + nested props) |
| **Chroma** | Yes (`collection.upsert`) | Yes | Yes (Mongo-style `where`) | **No native** (`where_document` $contains only) | Yes | **No** (flat) |
| **Elasticsearch** | Yes (`doc_as_upsert` via `_bulk`) | Yes | Yes (`delete_by_query`) | Yes (`retriever` + RRF + reranker) | Yes (filterable mappings) | Yes (`flattened` / `nested`) |
| **Azure AI Search** | Yes (`merge_or_upload_documents`) | Yes | **Emulated** (search + delete loop) | Yes (BM25 + vector + semantic) | Yes (`filterable=True`) | No native; JSON string field |

---

## 3. Index & Algorithm Support

| DB | Default ANN | Other index types | Quantization options | Max dim |
|---|---|---|---|---|
| **pgvector** | HNSW (recommended) | IVFFlat, exact | half-precision, binary, sparse | 2 000 (vec) / 4 000 (halfvec) / 16 000 (bit) |
| **MongoDB Atlas** | HNSW | flat | scalar, binary | 4 096 |
| **Milvus** | HNSW (recommended) | FLAT, IVF_FLAT, IVF_SQ8, IVF_PQ, DiskANN, GPU_IVF_PQ, CAGRA | scalar, PQ, binary | 32 768 |
| **Qdrant** | HNSW | n/a (only HNSW) | scalar, product, binary | 65 536 |
| **Pinecone** | proprietary | n/a | server-side | 20 000 |
| **Weaviate** | HNSW | flat, dynamic | scalar, PQ, BQ (binary) | 65 535 |
| **Chroma** | HNSW | SPANN (1.5+) | none currently | not enforced (typically 4 096) |
| **Elasticsearch** | HNSW | flat | int8, int4, BBQ (binary) | 4 096 |
| **Azure AI Search** | HNSW | exhaustive (eknn) | scalar, binary | 3 072 (vector field), but profiles enforce |

---

## 4. Scale & Performance Anchors

> Numbers are conservative production guidance, not theoretical maxima. Single-node where applicable.

| DB | Practical scale per node | UPSERT throughput (1536-dim) | Query p95 (k=10) | Recall@10 (default config) |
|---|---|---|---|---|
| **pgvector** | 200 M | 6–25 k vec/s (executemany / COPY) | 2–8 ms | 0.97 |
| **MongoDB Atlas** | 100 M (dedicated Search Node) | ~3 k docs/s (`bulk_write`) | 15–40 ms | 0.95 |
| **Milvus** | 1 B+ (cluster) | ~30 k vec/s (per QueryNode) | 3–10 ms | 0.97 |
| **Qdrant** | 500 M | ~20 k vec/s (gRPC) | 1–3 ms | 0.98 |
| **Pinecone** (serverless) | unbounded (managed) | ~500–1 500 vec/s | 25–60 ms | 0.96 |
| **Weaviate** | 100 M | ~6 k vec/s (dynamic batch) | 4–10 ms | 0.96 |
| **Chroma** | 50 M | ~3 k vec/s | 2–6 ms (in-process) | 0.95 |
| **Elasticsearch** | 500 M (cluster) | ~30 k vec/s (`_bulk`) | 6–15 ms | 0.95 (BBQ + rerank) |
| **Azure AI Search** | 50 M (S1) | ~1 500 docs/s | 12–35 ms | 0.95 (scalar quant + rerank) |

---

## 5. Python SDK Quality (1–5, Lake4Rag dev-experience perspective)

> Subjective rating focused on type hints, docs, async support, batch ergonomics, and pyproject extras compatibility.

| DB | Rating | Notes |
|---|:---:|---|
| **pgvector** | **5** | psycopg 3 + `pgvector.psycopg`. Mature, typed, asyncpg path also clean. |
| **MongoDB Atlas** | **5** | `pymongo` 4.10+ is excellent; Motor for async; first-class type hints. |
| **Qdrant** | **5** | Typed everywhere, sync/async parity, solid in-process mode for tests. |
| **Milvus** | **4** | `MilvusClient` is the right surface; some legacy ORM cruft remains. |
| **Weaviate v4** | **4** | Big jump from v3; gRPC-only is a strong choice; some surface still in flux. |
| **Pinecone** | **4** | Renamed package to `pinecone` is confusing; otherwise clean. |
| **Elasticsearch** | **4** | Powerful but verbose; use `helpers.bulk` and `pack_dense_vector`. |
| **Azure AI Search** | **3.5** | 12.0.0 brought breaking changes; decent typing, no async client for index management. |
| **Chroma** | **3.5** | Friendly but small surface; weak nested-metadata support. |

---

## 6. Pricing (managed) / Hardware Floor (self-hosted)

| DB | Free tier | Cheapest production tier (US-east, 2026) | Hardware floor for 10 M × 1536-dim |
|---|---|---|---|
| **pgvector** | n/a (use managed Postgres free tiers) | Supabase Pro $25 / Neon $19 | 8 vCPU / 32 GB RAM / SSD |
| **MongoDB Atlas** | M0 free | M10 ~$60–80 / mo | M50 + Search Node (~$1 k+ / mo) |
| **Milvus** | OSS / Zilliz free 5M | Zilliz Standard cluster ~$200 / mo | 4 vCPU / 16 GB / S3 (OSS standalone) |
| **Qdrant** | Cloud free 1 GB | Cloud cluster ~$220 / mo | 8 vCPU / 32 GB / NVMe |
| **Pinecone** | yes (serverless quotas) | $10–$50 typical / dev | n/a (managed) |
| **Weaviate** | sandbox | Cloud Standard ~$95 / mo | 8 vCPU / 32 GB / NVMe |
| **Chroma** | OSS / Cloud free | Cloud pay-as-you-go | 4 vCPU / 16 GB / SSD |
| **Elasticsearch** | n/a (OSS install) | Elastic Cloud Standard ~$95 / mo | 16 vCPU / 64 GB / NVMe (cluster of 3) |
| **Azure AI Search** | Free 50 MB | Basic ~$75, S1 ~$250 | n/a (managed) |

---

## 7. "Best for…" — Lake4Rag Use-Case Routing

| Use case | Recommended sink | Reason |
|---|---|---|
| Customer already on Postgres | **pgvector** | Zero new infra; ACID; SQL joins; cheapest path. |
| Customer already on Atlas | **MongoDB Atlas** | Vectors + docs colocated; hybrid + RRF native. |
| Customer wants pure managed, simplest ops | **Pinecone** | Serverless, namespaces, zero idle cost. |
| Customer is on Azure / Foundry | **Azure AI Search** | Entra ID, RBAC, semantic ranker, integrated. |
| Customer wants hybrid (BM25 + ANN) out of the box | **Weaviate** or **Elasticsearch** | Single API for hybrid + reranker. |
| Customer needs ≥ 100 M vectors at high QPS | **Milvus** or **Qdrant** | Distributed, GPU support; sub-10 ms p95. |
| Best UPSERT/DELETE ergonomics in <500 LOC of sink code | **Qdrant** | Cleanest data plane; gRPC; in-memory tests. |
| Local dev / unit tests / CI default | **Chroma** (embedded) or **Qdrant** (`:memory:`) | No external service. |
| Multi-tenant SaaS | **Pinecone** (namespaces) or **Weaviate** (tenants) | Server-side isolation. |
| Air-gapped / sovereign deployment | **pgvector**, **Milvus**, **Qdrant**, **Weaviate** | OSS, easy to audit. |
| Heavy metadata + nested filters | **Atlas**, **pgvector** (JSONB), **Weaviate** (nested objects) | Best filter expressivity. |

---

## 8. Lake4Rag CDF Compatibility

> **Lake4Rag's CDF stream emits four kinds of rows:** `insert`, `update_postimage`, `update_preimage` (paired), `delete`. The sink is responsible for translating them into idempotent UPSERT / DELETE BY ID calls.

| DB | Single-call UPSERT? | Single-call DELETE BY ID list? | Tombstone visibility lag | CDF readiness |
|---|---|---|---|---|
| **pgvector** | yes | yes | none (MVCC) | Excellent |
| **Atlas** | yes | yes | none (transactional) | Excellent |
| **Milvus** | yes | yes | up to compaction interval (seconds) | Very good |
| **Qdrant** | yes | yes | none | Excellent |
| **Pinecone** | yes | yes | <1 s | Good |
| **Weaviate** | yes (dynamic batch) | yes (`Filter.by_id`) | <1 s | Good |
| **Chroma** | yes | yes | none | Excellent (single-host) |
| **Elasticsearch** | yes (`doc_as_upsert`) | yes (`_bulk`) | refresh interval (default 1 s) | Very good |
| **Azure AI Search** | yes | yes | <1 s | Good |

---

## 9. Quick Decision Tree

```
Customer says "I want vector search" — ask:

1. Do you already run Postgres at scale?
   yes -> pgvector (default)
   no  -> 2.

2. Do you already run MongoDB Atlas?
   yes -> Atlas Vector Search
   no  -> 3.

3. Are you on Azure with Microsoft Foundry / Azure OpenAI?
   yes -> Azure AI Search
   no  -> 4.

4. Are you on Elastic Stack today?
   yes -> Elasticsearch dense_vector
   no  -> 5.

5. Need pure managed with zero ops?
   yes & on AWS/GCP/Azure -> Pinecone Serverless
   yes & wants OSS server  -> Qdrant Cloud
   no                       -> 6.

6. Need >100M vectors at <10ms p95?
   yes -> Milvus distributed
   no  -> 7.

7. Need hybrid (BM25 + ANN) + rerank without writing fusion code?
   yes -> Weaviate
   no  -> 8.

8. Just need a friendly default for prototypes / tests?
        -> Chroma (embedded)
```

---

## 10. Lake4Rag v0.1 Sink Priority (recommendation)

The repo already has stubs for `pgvector`, `qdrant`, `mongodb`, `milvus`, `pinecone`, plus a native lake sink. Based on this comparison the v0.1 release should harden these in this order:

1. **pgvector** — broadest install base; cleanest UPSERT semantics; doubles as the default for Lake4Rag tutorials and integration tests against a Postgres in CI.
2. **Qdrant** — best-in-class API ergonomics; tiny code path; the in-process mode unlocks fast unit tests for the framework itself.
3. **Pinecone Serverless** — large SaaS user base; smallest sink to maintain (managed-only, namespace-friendly).
4. **MongoDB Atlas** — large enterprise install base; the bulk_write pattern is well understood; hybrid + RRF land for free.
5. **Milvus** — for customers needing scale beyond what pgvector / Atlas can absorb.

The remaining four (Weaviate, Chroma, Elasticsearch, Azure AI Search) ship as v0.2 — Azure AI Search should be promoted to v0.1 only if the design partner pipeline has Azure-heavy customers (very likely given Microsoft Foundry).
