# The Lakehouse Pattern — Compute / Storage Separation for RAG

> **Verdict:** Lake4Rag is a **lakehouse-native** framework. Embracing the
> lakehouse pattern (open table format on cheap object storage, decoupled
> from compute) means RAG pipelines inherit the operational, cost, and
> governance properties that data engineering teams already expect from
> Delta Lake / Iceberg. We avoid the trap that every other RAG framework
> falls into — coupling state to a single vector DB.

---

## 1. The Origin — *Lakehouse* (CIDR 2021)

The term **Lakehouse** was coined in the 2021 CIDR paper:

> **Lakehouse: A New Generation of Open Platforms that Unify Data
> Warehousing and Advanced Analytics**
> Michael Armbrust, Ali Ghodsi, Reynold Xin, Matei Zaharia (Databricks)
> CIDR 2021, January 11–15.
> <https://www.cidrdb.org/cidr2021/papers/cidr2021_paper17.pdf>

The paper defines a Lakehouse as a data management system based on
**low-cost, directly-accessible storage** (cloud object stores) with
**transactional table formats** layered on top, giving the same
ACID/governance/performance properties as a data warehouse but on the same
files that are usable by ML/Python/Spark workloads.

### The three generations the paper identifies

| Gen | Era         | Architecture                                 | Critical limitations                       |
| --- | ----------- | -------------------------------------------- | ------------------------------------------ |
| 1   | 1980s–2010s | On-prem **data warehouses** — coupled compute and storage in vertical appliances | Eye-watering cost; locked-in formats; weak ML support |
| 2   | 2010s       | **Two-tier**: Data lake (S3 + open files) for ML/data-science, EDW for BI       | Data drift between tiers; ETL duplication; staleness; complexity |
| 3   | 2020s       | **Lakehouse**: open table formats (Delta, Iceberg, Hudi) on object storage with first-class ML, BI, streaming | (Lake4Rag adds: first-class **RAG**)        |

> Source: CIDR 2021 paper §1
> Source: <https://databricks.com/research/lakehouse-a-new-generation-of-open-platforms-that-unify-data-warehousing-and-advanced-analytics>

---

## 2. The Five Lakehouse Tenets (and how Lake4Rag honors each)

| Tenet                                          | Lake4Rag implementation                             |
| ---------------------------------------------- | --------------------------------------------------- |
| 1. Open file format                            | Apache **Parquet** (via Delta Lake on top)         |
| 2. Open table format with ACID                 | **Delta Lake** (via `delta-rs`); pluggable for Iceberg/Hudi |
| 3. Cheap, decoupled storage                    | Any S3-compatible object store: S3, ADLS, GCS, R2, MinIO |
| 4. First-class ML / Python                     | **Polars** + **PyArrow** zero-copy; Hugging Face / OpenAI / Voyage embedders ride on the same tables |
| 5. Performance competitive with warehouses     | Polars + Parquet pruning + Delta data-skipping; benchmark-competitive within a single node |

---

## 3. Compute / Storage Separation — Why It Matters for RAG

In every RAG framework that ships **today** (LangChain, LlamaIndex,
Haystack, txtai), state lives **inside the vector DB**. That's a 1980s data
warehouse architecture in disguise:

```
Source docs ──parse──> [opaque vector DB binary state]
                          ↑ compute & storage coupled here ↑
```

Lake4Rag inverts this:

```
Source docs ──parse──> Bronze (Delta on S3) ──chunk──> Silver (Delta on S3)
                                                          │
                                                          ↓ embed
                                                       Gold (Delta on S3)
                                                          │
                                                  CDF / open files
                                                          │
                                                          ↓
              Stateless, swappable compute → push to ANY vector DB
              (pgvector, Qdrant, Milvus, Pinecone, MongoDB, Weaviate, …)
```

### What the separation buys

| Capability                                              | Coupled (vector-DB-as-truth) | Lakehouse (Delta-as-truth)         |
| ------------------------------------------------------- | ---------------------------- | ---------------------------------- |
| Switch vector DB without re-embedding                   | ❌ re-run pipeline           | ✅ re-stream Gold CDF              |
| Run two vector DBs in parallel (A/B test, blue/green)   | ❌ duplicate ingest          | ✅ two CDF readers, one Gold table |
| Audit "which doc produced this answer" 12 months later  | ❌ vector DB doesn't keep raw | ✅ Bronze + time travel            |
| Bulk re-embed with new model (1B chunks)                | Hours of vector-DB inserts   | Re-embed in compute, bulk re-load  |
| Cheap blob storage                                      | $$ proprietary instance      | ¢¢ S3                              |
| Disaster recovery                                       | DB backup pipelines          | S3 replication (built-in)          |
| Open data — no vendor lock-in                           | ❌                           | ✅ anyone can read Parquet         |
| Multi-region                                            | DB-specific replication      | S3 cross-region replication        |
| Multi-tenant                                            | Schemas in one DB            | Per-tenant prefix on S3            |

---

## 4. Why Delta (and Why Pluggable to Iceberg / Hudi)

Lake4Rag chooses **Delta Lake** as the default open table format for three
reasons:

1. **Mature Rust + Python story.** `delta-rs` is mature, fast, and supports
   Change Data Feed (CDF) — which is the keystone of Lake4Rag's
   incremental sync. Iceberg's Python story is improving (PyIceberg) but
   CDC is less battle-tested.
2. **Compatibility with Databricks-style medallion tooling.** Tens of
   thousands of orgs run on Delta + medallion already — adoption friction
   drops dramatically.
3. **Ecosystem.** Delta Sharing, Unity Catalog, Lakehouse Federation, and
   the Apache 2.0 reference engine all plug in for free.

We keep the storage layer **pluggable** behind `BaseStorage`:

```python
class BaseStorage(Protocol):
    def write_bronze(self, df: pl.DataFrame, **opts) -> None: ...
    def read_silver(self, version: int | None = None) -> pl.LazyFrame: ...
    def cdf(self, table: str, starting_version: int) -> pl.LazyFrame: ...
    def vacuum(self, table: str, retention_hours: int = 168) -> None: ...
```

A user with an existing Iceberg lakehouse swaps in `IcebergStorage` at
config time — no other code changes.

---

## 5. The Object-Store Layer

Lake4Rag depends only on two abstractions provided by `delta-rs` and
`pyarrow.fs`:

```
┌────────────────────────────────────────────┐
│           Lake4Rag application             │
├────────────────────────────────────────────┤
│ Polars / delta-rs (Rust)                   │
├────────────────────────────────────────────┤
│ object_store crate (Rust): unified API     │
├──────┬──────┬──────┬──────┬──────┬─────────┤
│  S3  │ ADLS │ GCS  │ R2   │MinIO │ Local FS│
└──────┴──────┴──────┴──────┴──────┴─────────┘
```

A `pipeline.yaml` configures any of them with the same shape:

```yaml
storage:
  uri: s3://my-bucket/lake4rag/        # or abfss://, gs://, file:///, ...
  options:
    AWS_REGION: us-east-1
    AWS_S3_LOCKING_PROVIDER: dynamodb  # for multi-writer safety
    DELTA_DYNAMO_TABLE_NAME: lake4rag_locks
```

This is exactly the same pattern Databricks, Tabular, and OneLake use —
your code is portable across cloud providers from day one.

---

## 6. Lakehouse vs Data Warehouse vs Data Lake (for RAG)

| Property                                | Data Warehouse (Snowflake, BQ, Redshift) | Data Lake (S3 + Parquet)            | **Lakehouse (Delta on S3)**              |
| --------------------------------------- | ---------------------------------------- | ----------------------------------- | ---------------------------------------- |
| Storage cost                            | $$$$ proprietary                         | ¢ object storage                    | ¢ object storage                         |
| Schema enforcement                      | ✅ strong                                | ❌ none / file-by-file              | ✅ table-level                            |
| ACID transactions                       | ✅                                       | ❌                                  | ✅                                        |
| Time travel                             | ✅ (limited, e.g. Snowflake 90 days)      | ❌                                  | ✅ unbounded (until vacuum)               |
| Streaming + batch unified               | ⚠️ separate (Snowpipe / etc.)            | ❌                                  | ✅                                        |
| ML-friendly (open files, Python-native) | ❌ data export needed                    | ✅                                  | ✅                                        |
| Vendor lock-in                          | High                                     | Low                                 | Low                                      |
| **RAG state model**                     | Awkward (BLOB columns)                   | No transactions = no incrementals   | **Native fit** (CDF, time travel, schema) |

---

## 7. Why "Lakehouse-Native RAG" is a Differentiator

Every other RAG framework treats vector DBs as the system of record. That
implicitly means:

- The pipeline is **stateless** — re-running embeds *all* documents.
- The vector DB is your **only** source of truth.
- The vector DB is **proprietary** state — migrations are painful.
- There is no audit trail to "which raw bytes did this embedding come from."

Lake4Rag's bet is the opposite. **The lake is the source of truth. The
vector DB is a cache.**

This is the same architectural inversion that:

- Made Iceberg displace Hive metastore in modern warehousing.
- Made Snowflake's "external tables" and Databricks' "Lakehouse Federation"
  the new normal.
- Will make pgvector / Qdrant / Milvus look like CDN edges in front of the
  lakehouse.

---

## 8. Implementation Sketch — `LakehouseStorage`

```python
# src/lake4rag/storage/delta.py
from __future__ import annotations
from typing import Any
import polars as pl
from deltalake import DeltaTable, write_deltalake

from lake4rag.storage.base import BaseStorage


class DeltaLakeStorage(BaseStorage):
    """Delta Lake on any object store, via delta-rs."""

    def __init__(self, root_uri: str, options: dict[str, str] | None = None) -> None:
        self.root_uri = root_uri.rstrip("/")
        self.options = options or {}

    def _table_uri(self, table: str) -> str:
        return f"{self.root_uri}/{table}"

    # --- writes ----------------------------------------------------------------
    def write(
        self,
        table: str,
        df: pl.DataFrame,
        *,
        mode: str = "append",
        partition_by: list[str] | None = None,
        enable_cdf: bool = False,
    ) -> None:
        config: dict[str, str] = {}
        if enable_cdf:
            config = {
                "delta.enableChangeDataFeed": "true",
                "delta.minWriterVersion": "7",
                "delta.minReaderVersion": "3",
            }
        write_deltalake(
            self._table_uri(table),
            df.to_arrow(),
            mode=mode,                           # 'append' | 'overwrite' | 'merge'
            partition_by=partition_by,
            storage_options=self.options,
            configuration=config or None,
        )

    # --- reads -----------------------------------------------------------------
    def read(self, table: str, version: int | None = None) -> pl.LazyFrame:
        dt = DeltaTable(self._table_uri(table), storage_options=self.options)
        if version is not None:
            dt.load_as_version(version)
        return pl.scan_delta(self._table_uri(table), storage_options=self.options)

    # --- CDF -------------------------------------------------------------------
    def cdf(
        self,
        table: str,
        starting_version: int,
        ending_version: int | None = None,
    ) -> pl.LazyFrame:
        dt = DeltaTable(self._table_uri(table), storage_options=self.options)
        arrow_tbl = dt.load_cdf(
            starting_version=starting_version,
            ending_version=ending_version,
        ).read_all()
        return pl.from_arrow(arrow_tbl).lazy()

    # --- maintenance -----------------------------------------------------------
    def vacuum(self, table: str, retention_hours: int = 168) -> None:
        dt = DeltaTable(self._table_uri(table), storage_options=self.options)
        dt.vacuum(retention_hours=retention_hours, dry_run=False)

    def optimize(self, table: str) -> dict[str, Any]:
        dt = DeltaTable(self._table_uri(table), storage_options=self.options)
        return dt.optimize.compact()
```

Same `BaseStorage` interface; trivial to add `IcebergStorage` later.

---

## 9. Lakehouse + Streaming = Real-Time RAG

A future Lake4Rag iteration can:

1. **Stream Bronze writes** from a Kafka source (`kafka.write_bronze(...)`).
2. **Trigger downstream promotions** off Delta CDF subscriptions.
3. **Push to vector DBs** within seconds of source change.

This is the same pattern as Delta Live Tables (DLT) — Lake4Rag is the
"DLT for RAG."

---

## 10. The Critique — When the Lakehouse Pattern is *Wrong* for RAG

To be intellectually honest:

- **Tiny corpora (<10k docs).** A SQLite + sentence-transformers app is
  simpler. Lake4Rag's medallion overhead pays off at >100k docs.
- **Single-shot demos / hackathons.** A `chromadb` quickstart is faster.
- **Truly stateless RAG** (e.g. embedding a single user question per
  request and answering from a static index). The lakehouse is for the
  *pipeline*; the read path can still be a lean vector DB.
- **Latency-sensitive ingestion** (sub-second from doc create to
  searchable). CDF batching adds minutes; Lake4Rag is a near-real-time,
  not a real-time, framework.

We document these explicitly so users self-select.

---

## 11. Sources

- *Lakehouse: A New Generation of Open Platforms that Unify Data
  Warehousing and Advanced Analytics* (Armbrust, Ghodsi, Xin, Zaharia —
  CIDR 2021)
  <https://www.cidrdb.org/cidr2021/papers/cidr2021_paper17.pdf>
- Stanford mirror of the paper —
  <https://cs.stanford.edu/~matei/papers/2021/cidr_lakehouse.pdf>
- Berkeley mirror —
  <https://people.eecs.berkeley.edu/~matei/papers/2021/cidr_lakehouse.pdf>
- Databricks research page —
  <https://databricks.com/research/lakehouse-a-new-generation-of-open-platforms-that-unify-data-warehousing-and-advanced-analytics>
- Researchr metadata —
  <https://researchr.org/publication/Zaharia0XA21>
- Delta Lake — <https://delta.io/>
- delta-rs — <https://github.com/delta-io/delta-rs>
- Apache Iceberg — <https://iceberg.apache.org/>
- Apache Hudi — <https://hudi.apache.org/>
