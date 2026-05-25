# MongoDB Atlas Vector Search — Sink

> **TL;DR for Lake4Rag.** MongoDB Atlas Vector Search lets you keep documents and embeddings in one place, query them with a single `$vectorSearch` aggregation stage, and use the same `bulk_write` / `UpdateOne(upsert=True)` ergonomics every Mongo developer already knows. It's the right sink when the customer already runs Atlas and wants their RAG metadata + chunks colocated with operational data. Self-hosted Mongo (since 8.0) supports the `vectorSearch` index type, so this sink isn't strictly Atlas-only — but the managed Search Nodes are where it really shines.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest server | **MongoDB 8.0.x** (2026), Atlas runs latest stable; vector search GA since Dec 2024 |
| Latest PyMongo | **pymongo 4.16.x** (Apr 2026) |
| MongoDB License | **SSPL** (Server-Side Public License) — *not* OSI-approved; for the sink connector this only matters if we vendor the server, not the client. |
| Python driver license | **Apache 2.0** (`pymongo`) — fully compatible with Lake4Rag. |
| Atlas Vector Search docs | <https://www.mongodb.com/docs/atlas/atlas-vector-search/> |
| Index type | `vectorSearch` (Atlas Search native, distinct from regular Atlas Search) |
| Max dimensions | 4 096 (since 8.0); was 2 048 previously |
| 2026 features | `$vectorSearch` over arrays, `storedSource`, flat indexes for multi-tenant |

### Install

```bash
pip install "pymongo>=4.10" "motor>=3.7"        # motor only if you want async
# Optional helpers
pip install "bson>=0.5"                          # bundled with pymongo, listed here for clarity
```

For self-hosted MongoDB 8.0 with vector search:

```bash
docker run -d --name mongo --restart always -p 27017:27017 \
    -e MONGO_INITDB_ROOT_USERNAME=root \
    -e MONGO_INITDB_ROOT_PASSWORD=secret \
    mongodb/mongodb-enterprise-server:8.0
```

---

## 2. Architecture

- **Atlas managed.** A standard Atlas cluster (M10+) plus optional **Search Nodes** that run the `mongot` process to host vector indexes. Search nodes are sized independently — separating ANN compute from OLTP load is a major operational win.
- **Self-hosted (8.0+).** Enterprise Server can run search/vector indexes locally via `mongot`, gated by an Enterprise license.
- **Storage model.** Vectors are just BSON arrays (`bsonType: "double"`) on regular documents. The `vectorSearch` index is built and queried by `mongot`, not the WiredTiger engine.
- **Distance metrics.** `cosine`, `euclidean`, `dotProduct`.
- **Indexing algorithm.** HNSW under the hood, with optional **scalar / binary quantization** (since 7.0+) and 2026's "flat" index for small multi-tenant collections.

---

## 3. Connection & Auth

```python
from pymongo import MongoClient

# SRV string (Atlas)
client = MongoClient(
    "mongodb+srv://lake4rag:secret@cluster0.example.mongodb.net/?retryWrites=true&w=majority",
    appname="lake4rag-sink",
    server_api={"version": "1", "strict": False, "deprecationErrors": True},
)

# Standard URI (self-hosted)
client = MongoClient(
    "mongodb://lake4rag:secret@db1:27017,db2:27017/?replicaSet=rs0&authSource=admin"
)

db = client["rag"]
col = db["chunks"]
```

### Auth modes

| Mode | Notes |
|---|---|
| SCRAM-SHA-256 | Default. Username/password. |
| `MONGODB-AWS` | Atlas IAM via STS — preferred in AWS-hosted pipelines. |
| `MONGODB-OIDC` | OIDC tokens (workforce, workload identity). |
| X.509 client cert | High-security tenants. |
| Atlas API key (Admin API) | Only for index management calls; not data plane. |

### Async with Motor

```python
from motor.motor_asyncio import AsyncIOMotorClient

client = AsyncIOMotorClient(URI)
col = client["rag"]["chunks"]
await col.create_index([("chunk_id", 1)], unique=True)
```

---

## 4. Schema, Collection & Vector Index

MongoDB is schemaless at the document level, but the **search index** has a schema that you must declare.

```python
from pymongo.operations import SearchIndexModel

# 1. Plain unique index for upsert key
col.create_index([("chunk_id", 1)], unique=True, name="chunk_id_uq")

# 2. Atlas / Mongo 8.0 vector search index
vector_index = SearchIndexModel(
    name="vector_index",
    type="vectorSearch",
    definition={
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": 1536,
                "similarity": "cosine",     # cosine | euclidean | dotProduct
                "quantization": "scalar",   # none | scalar | binary
            },
            {"type": "filter", "path": "doc_id"},
            {"type": "filter", "path": "metadata.tenant_id"},
            {"type": "filter", "path": "metadata.locale"},
        ]
    },
)
col.create_search_index(model=vector_index)
```

> **Important Lake4Rag rule:** every metadata key you intend to filter on must be declared as a `filter` field in the index. Unlisted fields work only as `$match` *post*-filters, not as ANN pre-filters.

### Sample document shape (Lake4Rag Gold contract)

```jsonc
{
  "_id": "<ObjectId>",          // Mongo's internal id; we keep it
  "chunk_id": "doc-42::chunk-7", // PK from Lake4Rag Gold
  "doc_id": "doc-42",
  "text": "lorem ipsum…",
  "embedding": [0.012, -0.087, ...],      // 1536-dim
  "model": "text-embedding-3-small",
  "content_hash": "sha256:…",
  "embedded_at": ISODate("2026-05-15T01:00:00Z"),
  "metadata": {
    "tenant_id": "acme",
    "locale": "en",
    "source": "wiki",
    "tags": ["faq", "billing"]
  }
}
```

---

## 5. Insert API

```python
col.insert_many(
    [
        {"chunk_id": "c1", "doc_id": "d1", "text": "...", "embedding": [...]},
        {"chunk_id": "c2", "doc_id": "d1", "text": "...", "embedding": [...]},
    ],
    ordered=False,   # parallelize writes; tolerates per-doc failures
)
```

`insert_many` will fail if any doc collides on `chunk_id` (because of the unique index). For Lake4Rag CDF flow we never insert; we always **upsert**.

---

## 6. **UPSERT API (critical)**

There is no `$vectorSearch`-specific upsert; we use the canonical pattern:

### Single-doc UPSERT

```python
col.update_one(
    {"chunk_id": "c1"},
    {"$set": {
        "doc_id": "d1",
        "text": "...",
        "embedding": [...],
        "model": "text-embedding-3-small",
        "metadata": {"tenant_id": "acme"},
    }},
    upsert=True,
)
```

### Bulk UPSERT (Lake4Rag default path)

```python
from pymongo import UpdateOne

ops = [
    UpdateOne(
        {"chunk_id": row["chunk_id"]},
        {"$set": {
            "doc_id": row["doc_id"],
            "text": row["text"],
            "embedding": row["vector"],
            "model": row["model"],
            "content_hash": row["content_hash"],
            "embedded_at": row["embedded_at"],
            "metadata": row["metadata"],
        }},
        upsert=True,
    )
    for row in batch
]

result = col.bulk_write(ops, ordered=False)
print(result.modified_count, result.upserted_count, result.matched_count)
```

### Why `bulk_write` and not `replace_one`?

- `bulk_write` packs many ops in a single network round-trip (server-side parallelism).
- `ordered=False` means errors on individual rows don't abort the batch — perfect for at-least-once CDF replay.
- The unique `chunk_id` index turns the upsert into a true idempotent op.

> Mongo recommends batches up to **100 000 ops** per `bulk_write` (8.0). Practical sweet spot: **1 000 – 5 000** for 1536-dim embeddings (BSON document size dominates).

---

## 7. **DELETE BY ID & FILTER**

```python
col.delete_many({"chunk_id": {"$in": ["c1", "c2", "c3"]}})

col.delete_many({"doc_id": "d1"})

col.delete_many({"metadata.tenant_id": "acme", "embedded_at": {"$lt": cutoff}})
```

`delete_many` is one round-trip and acts atomically per shard. For an oversized array (>100k IDs), shard your batches in Lake4Rag's `SinkRunner`.

---

## 8. Batch Insert / Upsert Limits

| Limit | Value (8.0) |
|---|---|
| Max BSON document size | 16 MiB |
| Max ops per `bulk_write` | 100 000 |
| Max payload per `bulk_write` | 48 MB on the wire (server enforces) |
| Recommended batch for 1536-dim | 1 000 – 5 000 |
| Recommended batch for 3072-dim | 500 – 2 000 |

Tune `recommended_batch_size = 2_000`, `max_batch_size = 10_000` in `SinkCapabilities`.

---

## 9. Filter / Metadata Query Syntax

```python
pipeline = [
    {
        "$vectorSearch": {
            "index": "vector_index",
            "path": "embedding",
            "queryVector": query_vec,
            "numCandidates": 200,    # 10x – 20x of "limit" for good recall
            "limit": 10,
            "filter": {              # only fields declared as `filter` in the index
                "metadata.tenant_id": "acme",
                "metadata.locale": {"$in": ["en", "fr"]},
            },
        }
    },
    {
        "$project": {
            "_id": 0,
            "chunk_id": 1,
            "text": 1,
            "metadata": 1,
            "score": {"$meta": "vectorSearchScore"},
        }
    },
]
hits = list(col.aggregate(pipeline))
```

Operators allowed inside `filter`: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or`, `$not`, plus `$exists`. Range and equality on indexed `filter` fields cost essentially nothing — Atlas pushes them down to `mongot` as ANN pre-filters.

---

## 10. Hybrid Search

MongoDB has full Atlas Search (Lucene-based BM25) and Atlas Vector Search side by side. The 2026 idiom: **two `$search` stages followed by RRF in a `$rankFusion`**.

```python
pipeline = [
    {
        "$rankFusion": {
            "input": {
                "pipelines": {
                    "vector": [
                        {
                            "$vectorSearch": {
                                "index": "vector_index",
                                "path": "embedding",
                                "queryVector": query_vec,
                                "numCandidates": 200,
                                "limit": 50,
                            }
                        }
                    ],
                    "lexical": [
                        {
                            "$search": {
                                "index": "text_search",
                                "text": {"query": query_text, "path": "text"},
                            }
                        },
                        {"$limit": 50},
                    ],
                }
            },
            "combination": {"weights": {"vector": 0.6, "lexical": 0.4}},
        }
    },
    {"$limit": 10},
]
```

`$rankFusion` is GA in 8.0 — for older clusters fall back to running both pipelines client-side and merging via Python.

---

## 11. Pricing / Capacity (2026)

### Atlas (managed)

| Tier | RAM | Vector workload guidance |
|---|---|---|
| **M0** Free | 512 MB | Toy / unit tests only |
| **M10** | 2 GB | Up to ~300k 1536-dim chunks |
| **M30** | 8 GB | ~5M chunks |
| **M50** + Search Node | 32 GB / 32 GB | 30M+ chunks; recommended for production Lake4Rag |
| Search Nodes | Sized in vCPU/RAM independently | Add when ANN p99 starts to bleed |

Quantization roadmap: scalar (4 byte → 1 byte) cuts RAM by 4×; binary (4 byte → 1 bit) by 32× with re-rank. Always enable scalar quantization on >5M-vector indexes.

### Self-hosted

`mongod` + Enterprise license on a 16-vCPU / 64-GB box can comfortably hold 30 M × 1536-dim with scalar quantization. Vector indexes need ~`vectors × dim × 4 / 4` bytes RAM with scalar quant.

---

## 12. Suitability for Lake4Rag

**Use MongoDB Atlas as a sink when…**

- Customer already runs Atlas (huge install base in fintech, gaming, retail).
- They want hybrid (BM25 + ANN) with one query, one cluster, one billing line.
- Document-shaped metadata is variable / nested and they don't want JSONB gymnastics.
- They need a dataplane query API that doesn't change between OLTP and RAG.

**Avoid when…**

- License-sensitive open-source-only deployments (SSPL is a non-starter for some downstream redistributors — but again, the *client* is Apache 2.0).
- Sub-ms p99 ANN at thousands of QPS — Qdrant or Milvus are leaner.
- Very large filter cardinalities (>>1 M distinct values) per index — Atlas pre-filter strategies start hurting.

---

## 13. Sample MongoDBSink (skeleton)

```python
"""lake4rag/sinks/mongodb.py — illustrative."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
from pymongo import MongoClient, UpdateOne
from pymongo.errors import (
    AutoReconnect, ConnectionFailure, NetworkTimeout, OperationFailure,
)
from pymongo.operations import SearchIndexModel

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("mongodb")
@register_sink("atlas")
class MongoDBSink(BaseSink):
    name = "mongodb"

    def __init__(
        self,
        *,
        uri: str,
        database: str = "rag",
        collection: str = "chunks",
        index_name: str = "vector_index",
        similarity: str = "cosine",
        quantization: str = "scalar",       # none | scalar | binary
        filter_fields: tuple[str, ...] = ("doc_id", "metadata.tenant_id"),
    ) -> None:
        self._client = MongoClient(uri, appname="lake4rag")
        self._col = self._client[database][collection]
        self._idx = index_name
        self._similarity = similarity
        self._quant = quantization
        self._filter_fields = filter_fields

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            native_hybrid_search=True,
            nested_metadata=True,
            recommended_batch_size=2_000,
            max_batch_size=10_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        self._col.create_index([("chunk_id", 1)], unique=True, name="chunk_id_uq")
        existing = {i["name"] for i in self._col.list_search_indexes()}
        if self._idx in existing:
            return
        fields: list[dict[str, Any]] = [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": dim,
                "similarity": self._similarity,
                "quantization": self._quant,
            }
        ]
        for f in self._filter_fields:
            fields.append({"type": "filter", "path": f})
        self._col.create_search_index(
            SearchIndexModel(
                name=self._idx, type="vectorSearch",
                definition={"fields": fields},
            )
        )

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        ops = [
            UpdateOne(
                {"chunk_id": r["chunk_id"]},
                {"$set": {
                    "doc_id": r["doc_id"],
                    "text": r["text"],
                    "embedding": list(r["vector"]),
                    "model": r.get("model"),
                    "content_hash": r.get("content_hash"),
                    "embedded_at": r.get("embedded_at"),
                    "metadata": r.get("metadata") or {},
                }},
                upsert=True,
            )
            for r in rows.iter_rows(named=True)
        ]
        try:
            res = self._col.bulk_write(ops, ordered=False)
        except (AutoReconnect, ConnectionFailure, NetworkTimeout) as e:
            raise TransientSinkError(str(e)) from e
        except OperationFailure as e:
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(
            n_upserted=(res.modified_count or 0) + (res.upserted_count or 0)
        )

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        res = self._col.delete_many({"chunk_id": {"$in": list(chunk_ids)}})
        return SinkWriteResult(n_deleted=res.deleted_count)

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        res = self._col.delete_many(filter_dict)
        return SinkWriteResult(n_deleted=res.deleted_count)

    def health_check(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
```

---

## 14. Performance Notes

| Workload | Numbers (M50 + 32GB Search Node, 1536-dim, scalar quant) |
|---|---|
| Search index build | ~1 M chunks per 30 min |
| `$vectorSearch` (k=10, numCandidates=200) | 15–40 ms p95 |
| QPS at recall 0.95 | 800 – 2 500 |
| `bulk_write` upsert (2 000 / batch) | ~3 000 docs/s |
| `delete_many` ($in 5 000 ids) | <1 s |

Atlas gives free Search Node observability — watch `mongot` CPU and resident set; when either >75% sustained, scale up.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (`UpdateOne(upsert=True)` + unique index). |
| Bulk DELETE BY ID | Yes (`delete_many({"chunk_id": {"$in": ...}})`). |
| DELETE BY filter | Yes (full Mongo query). |
| Metadata pre-filter in ANN | Yes (`filter` clauses on declared filter paths). |
| Nested metadata | Excellent — Mongo's native shape. |
| Hybrid (BM25 + dense) | Yes (`$rankFusion`). |
| Server-side embedding | Limited (only via Atlas Vector Search "embedded models" preview). |
| Multi-tenant | Strong — by collection, by db, or by tenant_id filter. |
| Throughput for streaming sync | Good with batched `bulk_write`. |

---

## References

- Atlas Vector Search docs — <https://www.mongodb.com/docs/atlas/atlas-vector-search/>
- Vector Search changelog — <https://www.mongodb.com/docs/atlas/atlas-vector-search/changelog/>
- `$vectorSearch` reference — <https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/>
- `$rankFusion` (hybrid) — <https://www.mongodb.com/docs/manual/reference/operator/aggregation/rankFusion/>
- pymongo docs — <https://pymongo.readthedocs.io/en/stable/>
- Search Index management — <https://www.mongodb.com/docs/atlas/atlas-search/manage-indexes/>
- Quantization — <https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-quantization/>
