# Milvus / Zilliz Cloud — Sink

> **TL;DR for Lake4Rag.** Milvus is the de-facto open-source distributed vector DB. It scales horizontally to 10 B+ vectors, offers more index families than anything else (HNSW, IVF_FLAT, IVF_SQ8, IVF_PQ, DiskANN, GPU_IVF_PQ, …), and ships native UPSERT (since 2.3) plus Change Data Capture-friendly delete-by-PK semantics. The only catch: schemas must be declared up-front and the client surface is bigger. Recommended Lake4Rag tier-2 sink — for customers who need >100 M vectors with sub-10ms p95.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest server | **Milvus 2.5.x** (2026-Q1; `2.5.4`+ recommended) |
| Latest Python client | **pymilvus 2.5.x** (2026-Q1) |
| License (server) | **Apache 2.0** — fully Lake4Rag compatible |
| Repo | <https://github.com/milvus-io/milvus> |
| Docs | <https://milvus.io/docs/v2.5.x/> |
| Python SDK | `pymilvus` <https://github.com/milvus-io/pymilvus> |
| Managed | Zilliz Cloud <https://zilliz.com/cloud> |
| Stars | ~32k |
| Written in | Go (server) + C++ (Knowhere ANN core) |

### Install

```bash
# Python client
pip install "pymilvus>=2.5,<2.6"

# Embedded / lite (single-process testing — no Docker)
pip install "pymilvus[milvus_lite]>=2.5"

# Standalone server (Docker, recommended for dev)
curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh \
    | bash -s start

# Full distributed (Helm)
helm repo add milvus https://zilliztech.github.io/milvus-helm/
helm install milvus milvus/milvus
```

---

## 2. Architecture

- **Three deploy modes:**
  1. **Milvus Lite** — embedded SQLite-backed; single process, single host. Drop-in for unit tests.
  2. **Standalone** — single Docker container; fine up to ~50 M vectors.
  3. **Distributed** — micro-services (RootCoord, QueryCoord, DataCoord, IndexCoord, Proxy, QueryNode, DataNode, IndexNode) on K8s, with object storage (S3/MinIO/GCS) + Pulsar/Kafka + etcd. This is what scales to billions.
- **Zilliz Cloud** is the managed flavor (Standard, Enterprise, Serverless tiers).
- **Storage decoupled from compute**, very Snowflake-style. Vectors land in object storage; QueryNodes mmap or load segments on demand.
- **Index types:** HNSW, FLAT, IVF_FLAT, IVF_SQ8, IVF_PQ, DiskANN, BIN_FLAT, BIN_IVF_FLAT, plus GPU_IVF_FLAT, GPU_IVF_PQ, GPU_CAGRA, GPU_BRUTE_FORCE on GPU-enabled clusters.
- **Hybrid search.** First-class as of 2.4 — multi-vector fields + sparse `SPARSE_INVERTED_INDEX` + RRF/Weighted ranker.

---

## 3. Connection & Auth

```python
from pymilvus import MilvusClient

# Local Milvus Lite — fastest path for tests
client = MilvusClient(uri="./lake4rag.db")

# Self-hosted standalone
client = MilvusClient(uri="http://localhost:19530")

# Distributed cluster with auth
client = MilvusClient(
    uri="https://in03-xxxx.api.gcp-us-west1.zillizcloud.com",
    token="db_admin:secret",          # or "<api-key>" for Zilliz Cloud
    db_name="rag",
)
```

`MilvusClient` is the **2.4+ unified client** — it abstracts both Milvus Lite, Standalone and Distributed under the same surface. Use it. The older `Collection` ORM (`from pymilvus import Collection`) still works but is no longer recommended for new sinks.

### Auth modes

| Mode | Notes |
|---|---|
| Token (`user:pwd`) | Self-hosted with `common.security.authorizationEnabled = true`. |
| API key | Zilliz Cloud (single token form). |
| RBAC roles | DB / Collection / row-level (since 2.5). |
| TLS | mTLS supported via `secure=True` + cert paths. |

---

## 4. Schema, Collection, Index

```python
from pymilvus import MilvusClient, DataType

client = MilvusClient(uri="http://localhost:19530")

schema = client.create_schema(
    auto_id=False,
    enable_dynamic_field=True,        # extra metadata goes into reserved $meta
)

schema.add_field("chunk_id",     DataType.VARCHAR, max_length=256, is_primary=True)
schema.add_field("doc_id",       DataType.VARCHAR, max_length=256)
schema.add_field("text",         DataType.VARCHAR, max_length=65535)
schema.add_field("embedding",    DataType.FLOAT_VECTOR, dim=1536)
schema.add_field("model",        DataType.VARCHAR, max_length=64)
schema.add_field("content_hash", DataType.VARCHAR, max_length=64)
schema.add_field("embedded_at",  DataType.INT64)            # epoch ms
schema.add_field("tenant_id",    DataType.VARCHAR, max_length=64)

index_params = client.prepare_index_params()
index_params.add_index(
    field_name="embedding",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 128},
)
index_params.add_index(
    field_name="tenant_id",
    index_type="INVERTED",     # required for fast scalar filtering
)

client.create_collection(
    collection_name="lake4rag_chunks",
    schema=schema,
    index_params=index_params,
    consistency_level="Bounded",     # or "Strong" / "Eventually" / "Session"
)

# load into memory before queries
client.load_collection("lake4rag_chunks")
```

### Index family quick reference

| Index | Memory? | Build speed | Recall | When to use |
|---|---|---|---|---|
| **FLAT** | RAM | instant | 1.0 | Tiny corpora / golden truth. |
| **IVF_FLAT** | RAM | fast | ~0.95–0.98 | Static datasets, balanced cost. |
| **IVF_SQ8** | RAM (¼) | fast | ~0.92–0.96 | Memory-constrained nodes. |
| **IVF_PQ** | RAM (much smaller) | medium | ~0.85–0.92 | >100 M vectors, low memory. |
| **HNSW** | RAM | slow | ~0.97–0.99 | **Default for Lake4Rag.** Best recall/QPS. |
| **DISKANN** | Disk + small RAM | slow | ~0.95+ | >1 B vectors per node, NVMe. |
| **SPARSE_INVERTED_INDEX** | RAM | fast | n/a | Sparse vectors / hybrid. |
| **GPU_IVF_PQ / CAGRA** | GPU | very fast | ~0.95+ | GPU-equipped clusters. |

---

## 5. Insert API

```python
client.insert(
    collection_name="lake4rag_chunks",
    data=[
        {
            "chunk_id": "doc1::chunk1",
            "doc_id": "doc1",
            "text": "...",
            "embedding": [0.1, 0.2, ...],
            "model": "text-embedding-3-small",
            "content_hash": "sha256:...",
            "embedded_at": 1715731200000,
            "tenant_id": "acme",
        },
    ],
)
```

`insert` is **append-only**; if the primary key already exists you get a duplicate. **Use `upsert` for Lake4Rag CDF.**

---

## 6. **UPSERT API**

```python
res = client.upsert(
    collection_name="lake4rag_chunks",
    data=batch_records,        # list[dict] matching schema
)
print(res["upsert_count"])
```

Internally Milvus performs an *implicit delete + insert* keyed by primary key. The `auto_id` schema flag must be **False** for upsert to be legal.

### Notes & gotchas

- `upsert` on a collection with `consistency_level="Strong"` is more expensive — Lake4Rag default to `"Bounded"`.
- The `upsert` rebalances segments lazily; sustained churn requires periodic compaction (`client.compact("lake4rag_chunks")`).
- For >10k rows per call, prefer `BulkInsert` jobs (server-side import from S3 of Parquet/JSON), or shard the upsert into multiple calls.

---

## 7. **DELETE BY PK & FILTER**

### By PK (chunk_id)

```python
client.delete(
    collection_name="lake4rag_chunks",
    ids=chunk_ids,            # list[str]
)
```

### By boolean expression (filter)

```python
client.delete(
    collection_name="lake4rag_chunks",
    filter='tenant_id == "acme" and embedded_at < 1715731200000',
)
```

Filter syntax is Milvus's JSON expression DSL — supports `==`, `!=`, `<`, `>`, `in`, `like`, `&&`, `||`. Can also reference dynamic fields via `$meta["key"] == "value"`.

`delete` is logical (tombstone) until compaction. Reads after a delete return correctly because tombstones are merged at query time.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Max payload per `insert` / `upsert` | 64 MB by default (configurable `proxy.maxResultEntries`) |
| Practical batch for 1536-dim | 5 000 – 20 000 rows |
| Practical batch for 3072-dim | 2 000 – 8 000 rows |
| `BulkInsert` (S3 import) | ~256 MB per file; tens of files in parallel |
| Hard PK length | 256 by default for VARCHAR |
| Field count per schema | ≤ 256 |

`SinkCapabilities`: `recommended_batch_size = 5_000`, `max_batch_size = 20_000`.

---

## 9. Filter / Metadata Query

```python
hits = client.search(
    collection_name="lake4rag_chunks",
    data=[query_vec],
    anns_field="embedding",
    search_params={"metric_type": "COSINE", "params": {"ef": 128}},
    limit=10,
    filter='tenant_id == "acme" and embedded_at >= 1715731200000',
    output_fields=["chunk_id", "doc_id", "text"],
)[0]
```

For payload-style metadata, use `enable_dynamic_field=True` and reference `$meta["key"]` in filters. For best perf, declare the most common filter fields as scalar columns with `INVERTED` indexes.

---

## 10. Hybrid Search

```python
from pymilvus import AnnSearchRequest, RRFRanker

dense_req = AnnSearchRequest(
    data=[dense_vec], anns_field="embedding",
    param={"metric_type": "COSINE", "params": {"ef": 128}}, limit=50,
)
sparse_req = AnnSearchRequest(
    data=[{"indices": ids, "values": vals}],
    anns_field="sparse_emb",
    param={"metric_type": "IP"}, limit=50,
)

hits = client.hybrid_search(
    collection_name="lake4rag_chunks",
    reqs=[dense_req, sparse_req],
    rerank=RRFRanker(k=60),
    limit=10,
    output_fields=["chunk_id", "text"],
)
```

Requires a collection with **two vector fields** (one float, one sparse) plus matching indexes.

---

## 11. Pricing / Hardware

### Self-hosted

- Standalone: 4 vCPU / 16 GB RAM holds ~5 M × 1536-dim with HNSW.
- Distributed: 3 QueryNodes (8 vCPU / 32 GB each) + S3-compatible storage handles 100 M vectors comfortably.
- DiskANN unlocks billions per node on NVMe.

### Zilliz Cloud (managed)

| Tier | What you get |
|---|---|
| **Free** | 1 collection, 5M vectors. |
| **Serverless** | Pay per RU; warm-start latency. |
| **Standard / Performance / Capacity-optimized clusters** | Dedicated CU; storage **$0.040 / GB-month** (effective Jan 2026). |
| **Enterprise / Business Critical** | SLA-backed, RBAC, BYOK. |

---

## 12. Suitability for Lake4Rag

**Use Milvus when…**

- Customer expects > 100 M vectors at production load.
- They want index choice (HNSW + IVF_PQ for cold tiers + GPU for read replicas).
- They need horizontal sharding without app-side router code.
- They want to keep both sparse & dense vectors in one place.

**Avoid when…**

- Customer wants no extra ops surface — pgvector or Atlas wins there.
- Strong consistency on every write is required and tail latency must be <5 ms — Milvus's eventual segment compaction can spike p99 briefly.

---

## 13. Sample MilvusSink (skeleton)

```python
"""lake4rag/sinks/milvus.py — illustrative."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
from pymilvus import DataType, MilvusClient
from pymilvus.exceptions import MilvusException

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("milvus")
@register_sink("zilliz")
class MilvusSink(BaseSink):
    name = "milvus"

    def __init__(
        self,
        *,
        uri: str,
        token: str | None = None,
        db_name: str | None = None,
        collection: str = "lake4rag_chunks",
        metric_type: str = "COSINE",
        index_type: str = "HNSW",
        index_params: dict[str, Any] | None = None,
        consistency_level: str = "Bounded",
    ) -> None:
        self._client = MilvusClient(uri=uri, token=token, db_name=db_name)
        self._coll = collection
        self._metric = metric_type
        self._index_type = index_type
        self._index_params = index_params or {"M": 16, "efConstruction": 128}
        self._consistency = consistency_level

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            native_hybrid_search=True,
            nested_metadata=True,
            recommended_batch_size=5_000,
            max_batch_size=20_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        if self._client.has_collection(self._coll):
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=256, is_primary=True)
        schema.add_field("doc_id",   DataType.VARCHAR, max_length=256)
        schema.add_field("text",     DataType.VARCHAR, max_length=65535)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("model",    DataType.VARCHAR, max_length=64)
        schema.add_field("embedded_at", DataType.INT64)

        idx = self._client.prepare_index_params()
        idx.add_index(
            field_name="embedding",
            index_type=self._index_type,
            metric_type=self._metric,
            params=self._index_params,
        )

        self._client.create_collection(
            collection_name=self._coll,
            schema=schema,
            index_params=idx,
            consistency_level=self._consistency,
        )
        self._client.load_collection(self._coll)

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        records = [
            {
                "chunk_id": r["chunk_id"],
                "doc_id":   r.get("doc_id"),
                "text":     r.get("text"),
                "embedding": list(r["vector"]),
                "model":    r.get("model"),
                "embedded_at": int(r["embedded_at"].timestamp() * 1000)
                    if r.get("embedded_at") else 0,
                **(r.get("metadata") or {}),    # dynamic field expansion
            }
            for r in rows.iter_rows(named=True)
        ]
        try:
            res = self._client.upsert(self._coll, data=records)
        except MilvusException as e:
            if e.code in (1, 2, 6):
                raise TransientSinkError(str(e)) from e
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=res.get("upsert_count", len(records)))

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        res = self._client.delete(self._coll, ids=list(chunk_ids))
        return SinkWriteResult(n_deleted=res.get("delete_count", len(chunk_ids)))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        expr = " and ".join(f"{k} == {v!r}" for k, v in filter_dict.items())
        res = self._client.delete(self._coll, filter=expr)
        return SinkWriteResult(n_deleted=res.get("delete_count", 0))

    def health_check(self) -> bool:
        try:
            self._client.list_collections()
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
```

---

## 14. Performance

| Workload | Numbers |
|---|---|
| HNSW build | ~50 k vectors / s on 8 vCPU |
| QPS @ k=10 recall ≥ 0.95 | 2 k – 10 k (per QueryNode) |
| `upsert` 5 k batch | ~30k vectors/s sustained on 4-core proxy |
| `BulkInsert` from S3 | 100 k+ vectors/s per task |
| `delete` by PK 5 k batch | <100 ms |

Independently confirmed by VectorDBBench, ann-benchmarks, and Zilliz internal tests.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (`client.upsert`). |
| Bulk DELETE BY ID | Yes (`client.delete(ids=...)`). |
| DELETE BY filter | Yes (`filter=…` DSL). |
| Metadata pre-filter in ANN | Yes (scalar fields + INVERTED index). |
| Nested metadata | Yes via `enable_dynamic_field=True`. |
| Hybrid (sparse + dense) | Yes (multi-vector fields + `hybrid_search`). |
| Server-side embedding | Limited (Function module preview). |
| Multi-tenant | Strong (DBs, collections, partition keys, RBAC). |
| Streaming sync throughput | Excellent. |

---

## References

- Milvus docs (v2.5.x) — <https://milvus.io/docs/v2.5.x/>
- `MilvusClient.upsert` — <https://milvus.io/api-reference/pymilvus/v2.5.x/MilvusClient/Vector/upsert.md>
- `MilvusClient.delete` — <https://milvus.io/api-reference/pymilvus/v2.5.x/MilvusClient/Vector/delete.md>
- Index types — <https://milvus.io/docs/v2.5.x/index-vector-fields.md>
- Hybrid search — <https://milvus.io/docs/v2.5.x/multi-vector-search.md>
- Zilliz Cloud pricing — <https://zilliz.com/pricing>
- pymilvus repo — <https://github.com/milvus-io/pymilvus>
- Milvus performance / benchmarks — <https://milvus.io/docs/v2.5.x/benchmarking.md>
