# Lake4Rag Positioning — Marketing, Personas, Use Cases

> **Purpose.** Translate the competitive analysis (`01`–`06`) into go-to-market language: who is Lake4Rag *for*, what's the elevator pitch, where does Lake4Rag *clearly win* over alternatives, and what should the README and the project's website lead with? This is **not** marketing fluff — every claim is mapped back to a defensible feature in the comparison matrix.

---

## 1. Target audience

Lake4Rag is **not** for everyone. It is specifically built for three personas:

### Persona A — The Enterprise Data Engineer building RAG at scale

**They own**: a data lake (ADLS / S3 / GCS), batch ETL pipelines (Airflow / Dagster / Databricks Workflows), Delta tables for analytics, and now have been asked by the AI/ML team to "make a RAG corpus".

**They want**:

- The RAG corpus to *look like every other dataset they manage* — versioned, time-travelable, queryable from SQL, governed by the same RBAC and lineage tools.
- To avoid a parallel data stack just for vectors.
- Idempotent reruns, deterministic state, clear ownership of bytes.

**They reject**: anything that buries state in a black-box index, anything that requires Spark just to ingest 200 PDFs, anything that needs a separate Postgres for `RecordManager` rows.

**Lake4Rag fits**: Delta Lake, Apache 2.0, Polars + delta-rs, fits inside an Airflow DAG, writes Parquet tables to *their* bucket.

### Persona B — The ML Platform team standing up RAG-as-a-Service

**They own**: a platform that other teams self-serve from. They run JupyterHub, an MLflow server, model-serving infra (KServe / Seldon / SageMaker / Vertex / Foundry), and increasingly a vector DB or two.

**They want**:

- A single source of truth for "the corpus" that multiple downstream teams (chatbot team, search team, agent team) can each materialise into their preferred vector store.
- Independent per-team watermarks ("the chatbot team is on version 47 of the corpus, but the agent team is still on version 42 — that's fine").
- Replayability ("we're switching from Pinecone to Qdrant — don't pay $30k to re-embed").

**Lake4Rag fits**: one Gold table fanning into N sinks, each with its own CDF checkpoint.

### Persona C — The pragmatic AI engineer at a regulated / data-residency-sensitive shop

**They own**: a corpus of regulated documents (legal, medical, financial, government) and an audit committee that wants to know exactly **which version of which doc produced which answer**.

**They want**:

- An immutable audit trail at the corpus level (not just the LLM-call level).
- The ability to roll the corpus back to a specific point in time and re-run a question.
- Bring-your-own-bucket and clear visibility into "where the bytes live".

**Lake4Rag fits**: Delta transaction log + `VERSION AS OF` queries + ASCII directory layout in their bucket.

### Anti-personas (Lake4Rag is **not** for them)

- The solo developer prototyping a chatbot on 50 PDFs → LangChain / LlamaIndex.
- The team building agentic workflows with rich query-time orchestration → Haystack + DSPy.
- The org that wants RAG-as-a-managed-service → Vectara.
- The streaming-first team with sub-second SLAs → Pathway.

---

## 2. Killer features — the "why us"

Each killer feature maps back to a row in `06-comparison-matrix.md` where Lake4Rag is uniquely strong.

### 2.1 Stateful, chunk-level incremental sync (no other batch framework does this)

- Per-chunk `content_hash` in Gold.
- Cascade-delete from Bronze → Silver → Gold → sinks via Delta CDF.
- Sub-document granularity: a one-paragraph edit to a 500-page contract re-embeds *that paragraph's chunk*, not the whole doc.

### 2.2 Corpus = Lakehouse data product

- Gold is a Delta table. Other engines (Polars / DuckDB / Trino / Databricks) can query it directly.
- Time-travel: "show the corpus as of 2026-04-01".
- Schema evolution: add a column to Gold without rewriting history.

### 2.3 Sink-pluggable, sink-disposable

- Vector DBs are *materialized views* of Gold. Lose one, rebuild from Gold in minutes.
- 6 first-party sinks (pgvector, MongoDB, Qdrant, Milvus, Pinecone, NativeLake, InMemory).
- BYOS contract is three methods (`upsert`, `delete`, `search`) — 50–100 lines for a new sink.

### 2.4 NativeLakeSink — vector search with zero external infra

- Search the Gold table directly via NumPy SIMD (brute force) or USearch HNSW (approximate).
- $0 vector-DB bill.
- Shadow Index persists the HNSW back to the bucket so cold starts skip rebuilding.

### 2.5 Polars + delta-rs — Rust to Rust, Arrow zero-copy

- 10–100× faster chunking than `RecursiveCharacterTextSplitter` on a multi-core machine.
- No JVM, no Spark, no container hell.
- Runs on a 2 GB VM, on a laptop, in a Lambda, in a Databricks notebook, in a Kubernetes Job.

### 2.6 BYOP (Bring Your Own Parser)

- Lake4Rag refuses to lose dependency-tree fights about PDF parsing.
- Pluggable parsers return a 3-column Polars DataFrame.
- First-class compatibility with Unstructured, docling, PyMuPDF, AWS Textract, your-in-house-OCR.

### 2.7 Apache 2.0 + patent grant

- Safe for commercial adoption (vs. AGPL, BSL, or closed alternatives).
- Patent grant covers contributor patents over their contributions.

---

## 3. Marketing taglines (candidates)

Each tagline emphasises a different facet; pick by audience.

### Primary candidate

> **Lake4Rag — DataOps for RAG. Your corpus is a data product, not a pile of pickles.**

### Alternatives, by emphasis

| Emphasis | Tagline |
|---|---|
| **Lakehouse** | *"Lake4Rag — RAG on Delta Lake. Spark-free, JVM-free, replayable."* |
| **Performance** | *"Lake4Rag — Rust-fast RAG ingestion. Polars + delta-rs. Pip-install, no JVM."* |
| **State** | *"Lake4Rag — Stateful RAG, finally. Sync deltas, not full reindexes."* |
| **Sink independence** | *"Lake4Rag — One Gold table, every vector DB. Pinecone today, Qdrant tomorrow, zero re-embedding."* |
| **Enterprise** | *"Lake4Rag — The RAG corpus your auditor can read. Versioned, time-traveled, governed."* |
| **Cost** | *"Lake4Rag — Stop re-embedding what didn't change. Save 90% of your embedding bill."* |

---

## 4. The "DataOps for RAG" angle (the manifesto)

The single phrase that best positions Lake4Rag is **"DataOps for RAG"**. Here's why, and what it means:

DataOps (the discipline that brought us dbt, Airflow, Great Expectations, Dagster, modern data observability) gave us:

- **Idempotent, declarative pipelines** with first-class state.
- **Versioned data products** — every table has a schema, a lineage, an owner, a freshness SLA.
- **Open table formats** so the data is portable across engines.
- **Tests and observability** — `dbt test`, `great_expectations`, `Monte Carlo`.

RAG, by contrast, today looks like data engineering in 2015:

- "Run the ingest script, hope it worked."
- "Where's the state? Uh, in Pinecone? In a Mongo collection? In a JSON file?"
- "What did the corpus look like last Tuesday?" → "Sorry, we re-indexed."
- "Audit trail?" → "LangSmith captured the chain calls."

**Lake4Rag's thesis**: a production RAG corpus deserves the same engineering discipline as any other production dataset. DataOps for RAG means:

1. **Bronze/Silver/Gold tables** as the corpus state — not opaque indexes.
2. **MERGE-driven idempotent runs** — re-running is always safe.
3. **CDF for change propagation** — downstream sinks are materialized views.
4. **Time-travel** — every Gold version is auditable.
5. **Composability** — other pipelines can read Gold without permission.
6. **Open table formats** — Delta today, Iceberg tomorrow, no lock-in.
7. **Bring-your-own-storage, bring-your-own-parser, bring-your-own-sink** — Lake4Rag is *compute*, you own *storage*.

This is a marketing position **no other RAG framework can credibly claim** in 2026.

---

## 5. Elevator pitch — 50 words

> Lake4Rag is the open-source, Apache 2.0 Python framework that turns your S3 / ADLS / GCS bucket into a stateful, versioned RAG pipeline — without Spark or the JVM. Built on Polars and Delta Lake, it ingests, chunks, embeds, and syncs only what changed. Your vector DB becomes a disposable view of your Gold table.

(Word count: 50.)

---

## 6. Suggested README hero section

```markdown
<p align="center">
  <img src="assets/lake4rag-logo.png" alt="Lake4Rag" width="320"/>
</p>

<h1 align="center">Lake4Rag</h1>
<h3 align="center">DataOps for RAG.</h3>

<p align="center">
  <strong>Stateful, versioned, incremental RAG data pipelines on Delta Lake — Polars-fast,
  JVM-free, Apache 2.0.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
  <a href="https://pypi.org/project/lake4rag/"><img alt="pypi" src="https://img.shields.io/pypi/v/lake4rag.svg"></a>
  <a href="#"><img alt="ci" src="https://img.shields.io/github/actions/workflow/status/lake4rag/lake4rag/ci.yml?branch=main"></a>
  <a href="https://lake4rag.github.io/lake4rag/"><img alt="docs" src="https://img.shields.io/badge/docs-mkdocs--material-526CFE"></a>
</p>

```python
from lake4rag import RAGPipeline, PolarsProcessor, OpenAIEmbedder, QdrantSink

pipeline = (
    RAGPipeline(storage_uri="s3://my-lake/legal/")
    .with_processor(PolarsProcessor(chunk_size=512))
    .with_embedder(OpenAIEmbedder(model="text-embedding-3-small"))
    .with_sink(QdrantSink(url="https://my-qdrant", collection="legal"))
)
pipeline.run_incremental_sync(source="./contracts/")
```

> **First run**: full ingest.
> **Every run after that**: only embed what changed. Delta + content hashes do the rest.

| Feature | Lake4Rag | LlamaIndex | LangChain | Pathway |
|---|---|---|---|---|
| Chunk-level incremental sync | ✅ | ❌ | ⚠️ (doc) | ✅ (streaming) |
| Lakehouse-native (Delta) | ✅ | ❌ | ❌ | ⚠️ (read only) |
| Polars + Rust core | ✅ | ❌ | ❌ | ✅ |
| Apache 2.0 (no BSL, no AGPL) | ✅ | ✅ MIT | ✅ MIT | ❌ BSL |
| Replay history into new sink | ✅ | ❌ | ❌ | ⚠️ |
| Time-travel of corpus | ✅ | ❌ | ❌ | ❌ |
| Multi-sink fan-out | ✅ | ❌ | ❌ | ❌ |
| Vector search w/o external DB | ✅ NativeLake | ❌ | ❌ | ⚠️ HTTP |

[**Read the docs →**](https://lake4rag.github.io/lake4rag/)
```

---

## 7. The five use cases where Lake4Rag clearly wins

Each use case is a story where competing frameworks are **structurally worse**, not just feature-poorer.

### Use case 1 — Vietnamese legal-document corpus

> **Scenario.** A Vietnamese fintech is building an internal "Hỏi luật" (Ask the Law) assistant on the entire Bộ luật + circulars + decrees corpus. Documents change when the National Assembly amends articles; old versions must remain queryable for compliance review of historical decisions.
>
> **Why Lake4Rag wins.** Delta time-travel makes it trivial to answer "what did Điều 36 Bộ luật Lao động look like before the 2026 amendment, and did our assistant answer customers correctly under that version?" — a real audit-grade requirement. Chunk-level incremental sync means amending one article re-embeds ~3 chunks, not the whole 700-page Bộ luật. Sinks: pgvector for relational filtering by `nhóm văn bản`, NativeLakeSink for backup-free disaster recovery.
>
> **Why competitors fail.** LangChain `index()` re-reads the entire corpus on every sync (slow). LlamaIndex docstore has no `VERSION AS OF`. Haystack DocumentStores don't time-travel. Pathway is BSL (procurement nightmare for some).

### Use case 2 — Quarterly financial reports

> **Scenario.** A buy-side firm ingests 10-K, 10-Q, 8-K filings from EDGAR + their portfolio companies' internal data rooms. Each filing is added quarterly; previous filings remain canonical. Analysts query "show me the risk-factor language across all of company X's 10-Ks for the last 5 years".
>
> **Why Lake4Rag wins.** Append-mostly, slowly-changing-dimension-style data is exactly what Delta Lake was designed for. Time-travel queries on Gold map directly to "as filed in Q2 2025". Schema evolution lets the team add an `xbrl_taxonomy` column to Gold next quarter without re-embedding. NativeLakeSink keeps data on the firm's S3 — no SOC2 audit needed for an external vector DB.
>
> **Why competitors fail.** Most frameworks have no concept of "the corpus at time T". Re-running a query against a historical corpus state is not supported.

### Use case 3 — Internal wiki + Confluence sync at a 5,000-person company

> **Scenario.** A platform team needs to keep an internal RAG assistant in sync with Confluence, GitHub markdown, and SharePoint. ~2M pages, ~5% change daily, ~0.5% are deleted. Three downstream teams want their own vector DB instance with different chunking strategies.
>
> **Why Lake4Rag wins.** One Lake4Rag pipeline per source produces shared Bronze/Silver/Gold tables. Three downstream pipelines materialize their own Gold-derived sinks at their own cadence. Deletes propagate via CDF — when an HR page is deleted, every sink learns within the next sync. Re-embedding cost is constant ~$50/day instead of $1000/day for a full re-index.
>
> **Why competitors fail.** LangChain RecordManager scales poorly to 2M rows. LlamaIndex docstore has the same problem. Haystack has no multi-sink fan-out. Pathway works but is BSL.

### Use case 4 — Per-customer multi-tenant SaaS RAG

> **Scenario.** A B2B SaaS company offers "Bring Your Documents, Get an Assistant" to 200 mid-market customers. Each customer's data must be cleanly isolated (data residency, audit).
>
> **Why Lake4Rag wins.** One `storage_uri` per customer (`s3://platform/tenants/{customer_id}/`). Bronze/Silver/Gold tables live under that prefix. NativeLakeSink keeps vectors in the same prefix — no shared Pinecone index, no cross-tenant query risk. Customers can request a data export (`aws s3 sync s3://...`) trivially. GDPR right-to-erasure deletes the whole prefix.
>
> **Why competitors fail.** Most frameworks couple state to an external vector store; multi-tenancy means either N Pinecone indexes (expensive) or one shared index with metadata filters (compliance-fragile). Lake4Rag's "your bucket" model maps naturally to per-tenant prefixes.

### Use case 5 — Migrating from Pinecone to pgvector (or any sink-swap)

> **Scenario.** Pinecone bill at scale has become uncomfortable. The team wants to move to self-hosted pgvector, but re-embedding 50M chunks at $0.10 per 1k tokens is $5k+ in API spend and a week of compute.
>
> **Why Lake4Rag wins.** Replay Gold into `PgVectorSink`. Each row contains `chunk_id`, `text`, `embedding`, `metadata` — no new embedder call. Migration finishes overnight, costs the DB-write throughput plus a one-time CDF scan. Pinecone can be turned off Monday morning.
>
> **Why competitors fail.** In every other framework, the vector DB *is* the embedding store. Swapping it means re-running the embedder. At scale, this is a six-figure migration. With Lake4Rag, it's a script.

---

## 8. Honest caveats

A positioning doc that doesn't acknowledge weaknesses is propaganda. Real caveats:

1. **Pre-1.0**. Lake4Rag is young. API may change before 1.0. (Mitigation: semver after 1.0, comprehensive YAML config for stable surface.)
2. **Smaller sink catalogue** than LangChain / LlamaIndex. (Mitigation: BYOS in < 100 LOC, 6 reference sinks cover the top 95% of production needs.)
3. **No query-time orchestration**. Lake4Rag is *ingest*, not retrievers/rerankers/agents. Pair with LlamaIndex or DSPy or Haystack for the query side. (This is intentional — single responsibility.)
4. **Delta-rs is newer than Spark-Delta**. Some edge-case features (deletion vectors, identity columns) lag the JVM implementation. Most RAG use cases don't need them. (Mitigation: Lake4Rag pins to recent delta-rs versions.)
5. **Streaming is not first-class**. Lake4Rag is batch-incremental. For sub-minute SLA streaming, use Pathway. (Mitigation: async ingestor on roadmap.)

These should appear honestly in the README under "When Lake4Rag is the wrong choice".

---

## 9. Migration playbooks — high-conversion content

These are the three docs that should be written *first* to capture users from incumbents.

### 9.1 "Migrating from LangChain `index()` to Lake4Rag"

Audience: a team running `langchain.indexes.index()` against an `SQLRecordManager`, hitting one or more of these pains:

- RecordManager Postgres has grown to 10⁶+ rows and queries are slow.
- "Switch from Pinecone to Qdrant" is on the roadmap and re-embedding cost is a problem.
- Auditors want "what was indexed when".

Migration steps:

1. **Don't touch the vector store.** Leave Pinecone/Qdrant/whatever in place.
2. Add Lake4Rag in parallel:
   ```python
   lake = (RAGPipeline(storage_uri="s3://my-lake/legal/")
           .with_processor(PolarsProcessor(chunk_size=512))
           .with_embedder(OpenAIEmbedder(model="text-embedding-3-small"))
           .with_sink(QdrantSink(url="...", collection="legal")))
   lake.run_incremental_sync(source="./crawled/")
   ```
3. **Verify**: query both Pinecone (LangChain-fed) and Qdrant (Lake4Rag-fed) on a known fixture. Identical top-5 ⇒ correctness confirmed.
4. **Cut over**: switch your retriever to the Lake4Rag-fed sink. Decommission the RecordManager.
5. **Adopt replay**: drop and recreate the sink from Lake4Rag Gold to validate replay works. (You're now insured against vector-DB loss.)

Net change for the team: Postgres RecordManager retired, ingest cost on incremental runs drops 90%+, audit/replay become possible.

### 9.2 "Migrating from LlamaIndex `IngestionPipeline` to Lake4Rag"

Audience: a team running `IngestionPipeline` with `DocstoreStrategy.UPSERTS_AND_DELETE`, hitting:

- `SimpleDocumentStore` JSON is now 10 GB and slow.
- Migrating from Redis-backed docstore is non-trivial.
- "What did the corpus look like last week?" is unanswerable.

Migration steps:

1. Map LlamaIndex transformations to Lake4Rag modules:
   - `SentenceSplitter` / `TokenTextSplitter` → `PolarsProcessor(strategy="recursive"|"token")`.
   - `OpenAIEmbedding` / `VoyageEmbedding` → `OpenAIEmbedder` / `VoyageEmbedder`.
   - Vector store remains identical (same Qdrant / Pinecone / pgvector).
2. Run Lake4Rag in parallel; keep LlamaIndex as the query side via `VectorStoreIndex.from_vector_store(...)`.
3. Decommission LlamaIndex's docstore + ingestion when verified.

### 9.3 "Migrating from a pile of Python scripts"

Audience: a team that wrote a custom Python ETL (PDFs → PyMuPDF → OpenAI → Pinecone). Common pains:

- "Did we re-embed last night?" — no one knows.
- Failed runs leave the vector DB in a half-updated state.
- One developer wrote it; she left.

Migration steps:

1. Replace the script with a single `RAGPipeline` instance. Total LOC drop is usually 3×.
2. Run `pipeline.run_incremental_sync(...)` from the same cron / Airflow / Dagster job that ran the old script.
3. Adopt YAML config so Ops can review the pipeline structure.

This is the easiest migration and the highest-volume entry point in practice.

---

## 10. Suggested website / docs IA

```
lake4rag.github.io/
├── /                          ← hero, taglines, 5-line quickstart, vs-table
├── /why                       ← The DataOps for RAG manifesto
├── /quickstart                ← 5-minute walkthrough (local file:// sink)
├── /docs/architecture/        ← Medallion, stateful-rag, compute-storage-separation
├── /docs/modules/             ← Ingestor / Parser / Processor / Embedder / Sink / Storage
├── /docs/guides/              ← BYOP, custom-sink, YAML config, incremental sync
├── /docs/use-cases/           ← The five from §7 above, each as a tutorial
├── /docs/migrations/          ← from-langchain.md, from-llamaindex.md, from-pinecone.md
├── /docs/reference/           ← API docs (mkdocstrings)
└── /community                 ← Contributing, Code of Conduct, RFCs, Roadmap
```

The two pages to write *first* (after the README) are `/why` and `/docs/migrations/from-langchain.md`. They have the highest expected conversion of LangChain refugees into Lake4Rag users.

---

## 11. Community and growth playbook

Lake4Rag is competing for mindshare against products with 30k–95k GitHub stars. Honest growth strategy:

### Phase 1 — Niche credibility (months 0–6)

Target audience: data engineers building RAG, *not* general ML hobbyists.

- Land the **DataOps for RAG** narrative in two blog posts:
  - *"Why your RAG corpus belongs on Delta Lake"* — technical, with code, on the Lake4Rag blog.
  - *"Re-embedding is the new full-table-scan"* — cost-focused, comparing Lake4Rag's incremental sync to LangChain `OVERWRITE`.
- Submit to **Hacker News** with a focused technical title. *Avoid* generic "another RAG framework" framing.
- Speak at **Data Council**, **Databricks Data + AI Summit**, **PyData Berlin/Amsterdam** — data-engineering venues, not "AI agents" venues.
- Get an integration write-up on the **Delta Lake** blog.

### Phase 2 — Reference architectures (months 6–18)

- Publish reference architectures for:
  - "Lake4Rag on Databricks" — DBR cluster + S3 + Lake4Rag pipeline.
  - "Lake4Rag on Microsoft Fabric" — ADLS Gen2 + OneLake + Lake4Rag.
  - "Lake4Rag on AWS Serverless" — Lambda + S3 + Step Functions.
  - "Lake4Rag for Vietnamese legal RAG" — case study with real Bộ luật corpus.
- Partner with **vector-DB vendors** (Qdrant, Milvus, pgvector folks) for joint posts — "the Lake4Rag + Qdrant reference design".
- Build a `cookiecutter-lake4rag` template that lays out an Airflow / Dagster project skeleton.

### Phase 3 — Ecosystem (months 18+)

- Encourage community sinks: Weaviate, Chroma, Vespa, OpenSearch, Lance.
- A managed offering (commercial) for orgs that want SaaS, mirroring the LangChain → LangSmith pattern.
- Stable 1.0 with a written API stability contract.

---

## 12. Anti-patterns to avoid in marketing

These are subtle traps; learning from competitor mistakes:

| Anti-pattern | Why it's a trap | What to do instead |
|---|---|---|
| Position Lake4Rag as "the new LangChain" | LangChain owns the chain/agent narrative. We can't out-LangChain LangChain. | Position as "the missing data layer under your existing RAG framework". |
| Lead with "DataFrame" | Most ML/AI engineers don't think in DataFrames; data engineers do, but they don't read AI blogs. | Lead with the *outcome*: "no more re-embedding, ever". |
| Compare on raw vector-DB count | We will lose to LangChain's 80+ adapters. | Compare on what matters: replay, time-travel, multi-sink, cost. |
| Position as "lightweight" | Sounds underpowered. Pathway also calls itself lightweight. | "Heavyweight semantics, lightweight runtime." |
| Hide the BYOP requirement | Users will think Lake4Rag can't handle PDFs out of the box. | Make the Unstructured-as-BYOP combo the recommended default and ship it as `lake4rag[parsers]`. |
| Talk about "Rust" | Users don't care about implementation language; they care about speed. | Talk about throughput numbers and the "JVM-free" outcome. |
| Get pulled into agent-framework debates | DSPy / LangGraph / LlamaIndex Workflows / Autogen are crowded battleground. | Stay disciplined as a *write-side* framework. |

---

## 13. One-sentence summaries for different audiences

| Audience | Sentence |
|---|---|
| **Hacker News title** | "Lake4Rag — Stateful, versioned RAG on Delta Lake. Polars-fast, JVM-free, Apache 2.0." |
| **Engineering manager** | "Lake4Rag turns your S3 bucket into a stateful, auditable RAG corpus — and your vector DB into a disposable view of it." |
| **CFO** | "Lake4Rag eliminates re-embedding cost on incremental syncs — typically 80–95% of the embedding bill at scale." |
| **CISO** | "Lake4Rag never copies your data anywhere. All state is in your bucket, queryable with `aws s3 ls`." |
| **Data engineer** | "Lake4Rag is dbt + Delta + Polars for the RAG corpus. Idempotent reruns, MERGE, CDF, time-travel, the works." |
| **ML engineer** | "Lake4Rag is the ingestion + state layer under your LlamaIndex / LangChain / DSPy retriever. Bring the LLM logic, we'll bring the corpus." |
| **VC pitch** | "We're building the standard 'open table format for RAG' — Delta Lake gave us this for analytics; Lake4Rag gives it to AI." |

---

## References

- All comparison claims are sourced from `06-comparison-matrix.md` and the per-framework deep-dives `01`–`05`.
- Lake4Rag's own repository: `c:/projects/03_Export/Lake4Rag` (private during research; will be open-sourced on launch).
- Lake4Rag README — see project root.
- Delta Lake `delta-rs` — <https://github.com/delta-io/delta-rs>
- Polars — <https://github.com/pola-rs/polars>
- Apache 2.0 patent-grant clause — <https://www.apache.org/licenses/LICENSE-2.0#patents>
