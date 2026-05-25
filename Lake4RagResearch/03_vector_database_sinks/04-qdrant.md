# Qdrant — Sink

> **TL;DR for Lake4Rag.** Qdrant has the cleanest UPSERT API of any database in this report. Its data model maps 1:1 onto Lake4Rag's Gold table — `chunk_id` becomes the point ID, the vector goes verbatim, and any extra columns become payload. It supports native sparse vectors (so we get hybrid search out of the box), payload-based pre-filtering at ANN time, and a usable in-memory mode for unit tests. Best balance of performance and ergonomics for v0.1; we will ship the Qdrant sink as the **second priority** alongside pgvector.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest server | **Qdrant 1.17.x** (2026-Q1) |
| Latest Python client | **qdrant-client 1.17.1** (2026-03-13) |
| License | **Apache 2.0** (server *and* client) — fully Lake4Rag compatible |
| Repo (server) | <https://github.com/qdrant/qdrant> |
| Repo (client) | <https://github.com/qdrant/qdrant-client> |
| Docs | <https://qdrant.tech/documentation/> |
| Cloud | Qdrant Cloud (managed; AWS / GCP / Azure) |
| Written in | Rust |

### Install

```bash
# Python client (covers REST + gRPC + local / in-memory)
pip install "qdrant-client[fastembed]>=1.17"

# Server (Docker, recommended)
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
    -v qdrant_storage:/qdrant/storage \
    qdrant/qdrant:v1.17.1
```

---

## 2. Architecture

- **Server** is a single Rust binary; storage is RocksDB-backed; ANN is HNSW with optional **scalar / product / binary quantization**.
- **Distribution** via *clusters* — partitioning by point ID (since 1.0); replication 1–N.
- **In-process / local mode** (`QdrantClient(":memory:")` or `path="./local"`): drop-in API, perfect for tests and CI. *Note: `:memory:` is single-thread; production ALWAYS hits a server.*
- **Two transports.** REST (port 6333) and **gRPC (6334) — significantly faster for batch upsert; recommend gRPC for the sink.**
- **Payload.** Per-point JSON; can be indexed (keyword, integer, float, geo, datetime, bool, text, uuid).
- **Multiple vectors per point.** Named vectors (`{"dense": ..., "sparse": ...}`) — first-class hybrid.

---

## 3. Connection & Auth

```python
from qdrant_client import QdrantClient, AsyncQdrantClient

client = QdrantClient(
    url="https://your-cluster.qdrant.io:6333",
    api_key=os.environ["QDRANT_API_KEY"],
    prefer_grpc=True,        # IMPORTANT for the sink
    timeout=60,
)
```

Variants:

```python
QdrantClient(host="localhost", port=6333)        # self-hosted REST
QdrantClient(host="localhost", grpc_port=6334)   # self-hosted gRPC
QdrantClient(":memory:")                         # tests
QdrantClient(path="/var/lake4rag/qdrant_local")  # local persistent (single process)
```

`AsyncQdrantClient` mirrors every method as `async def`.

### Auth

| Mode | Notes |
|---|---|
| API key (`api_key=...`) | Default in Qdrant Cloud and any server with `service.api_key` set. |
| TLS | Required in cloud; self-hosted via `https=True` and `prefer_grpc` over TLS. |
| JWT | Optional if `service.jwt_rbac` is enabled (1.10+). |

---

## 4. Schema, Collection & Index

```python
from qdrant_client import models

client.create_collection(
    collection_name="lake4rag_chunks",
    vectors_config={
        "dense": models.VectorParams(
            size=1536, distance=models.Distance.COSINE,
            on_disk=True,
        ),
    },
    sparse_vectors_config={
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF,
        ),
    },
    hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, on_disk=True),
    optimizers_config=models.OptimizersConfigDiff(default_segment_number=4),
    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True,
        )
    ),
)
```

Then declare **payload indexes** for any field you intend to filter on:

```python
for field, schema in [
    ("doc_id",                  models.PayloadSchemaType.KEYWORD),
    ("chunk_id",                models.PayloadSchemaType.KEYWORD),
    ("metadata.tenant_id",      models.PayloadSchemaType.KEYWORD),
    ("metadata.locale",         models.PayloadSchemaType.KEYWORD),
    ("embedded_at",             models.PayloadSchemaType.DATETIME),
]:
    client.create_payload_index(
        collection_name="lake4rag_chunks",
        field_name=field,
        field_schema=schema,
    )
```

> **Critical correctness note.** Qdrant point IDs must be **`int` or UUID-string**. Lake4Rag's `chunk_id` is an arbitrary string (often `"docId::chunkN"`). Use a deterministic UUID from `uuid.uuid5(NAMESPACE_OID, chunk_id)` and store the original `chunk_id` in the payload so we can round-trip it.

---

## 5. Insert API

```python
from qdrant_client import models
import uuid

points = [
    models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_OID, "doc1::chunk1")),
        vector={"dense": [0.1, 0.2, ...]},
        payload={"chunk_id": "doc1::chunk1", "doc_id": "doc1", "text": "..."},
    ),
]

client.upsert(collection_name="lake4rag_chunks", points=points, wait=True)
```

`upsert` and `upload_points` are interchangeable for inserts (they both upsert).

---

## 6. **UPSERT API (Qdrant's killer feature)**

Qdrant's `client.upsert()` is **idempotent by ID, single-call, batched, and atomic**. No `ON CONFLICT`, no diff sets, no replace-vs-insert decision.

```python
from qdrant_client import models
import uuid

def to_point(row: dict) -> models.PointStruct:
    return models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_OID, row["chunk_id"])),
        vector={"dense": row["vector"]},
        payload={
            "chunk_id":     row["chunk_id"],
            "doc_id":       row["doc_id"],
            "text":         row["text"],
            "model":        row.get("model"),
            "content_hash": row.get("content_hash"),
            "embedded_at":  row["embedded_at"],
            "metadata":     row.get("metadata") or {},
        },
    )

result = client.upsert(
    collection_name="lake4rag_chunks",
    points=[to_point(r) for r in batch],
    wait=False,                # async server-side; we ack on the next CDF tick
)
```

### High-throughput option: `upload_collection`

For initial bulk loads (Bronze → Gold first hydration) the helper `upload_collection` shards across threads:

```python
client.upload_collection(
    collection_name="lake4rag_chunks",
    ids=[str(uuid.uuid5(uuid.NAMESPACE_OID, r["chunk_id"])) for r in batch],
    vectors=[{"dense": r["vector"]} for r in batch],
    payload=[r["payload"] for r in batch],
    parallel=4,
    batch_size=512,
)
```

### Hybrid (dense + sparse) UPSERT

```python
points.append(models.PointStruct(
    id=pid,
    vector={
        "dense": dense_vec,
        "bm25": models.SparseVector(indices=token_ids, values=token_weights),
    },
    payload=payload,
))
```

---

## 7. **DELETE BY ID & FILTER**

```python
client.delete(
    collection_name="lake4rag_chunks",
    points_selector=models.PointIdsList(
        points=[str(uuid.uuid5(uuid.NAMESPACE_OID, cid)) for cid in chunk_ids],
    ),
    wait=True,
)
```

```python
client.delete(
    collection_name="lake4rag_chunks",
    points_selector=models.FilterSelector(
        filter=models.Filter(must=[
            models.FieldCondition(
                key="metadata.tenant_id",
                match=models.MatchValue(value="acme"),
            ),
        ]),
    ),
)
```

The `FilterSelector` form is **Qdrant-only** (most other DBs need a select + delete loop) — Lake4Rag should expose this as `native_delete_by_filter=True`.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Practical points per `upsert` | 256 – 2 048 (gRPC) |
| Practical points per `upload_collection` batch | 512 |
| Hard limit on a single request | 33 MB on REST; significantly higher on gRPC |
| Recommended `parallel` for `upload_collection` | 2 – 8 |
| Optimal payload size | <100 KB / point |

For 1536-dim float32 vectors @ 2 048 / batch ≈ 12 MB — fine over gRPC.

`SinkCapabilities`: `recommended_batch_size = 1024`, `max_batch_size = 4_096`.

---

## 9. Filter / Metadata Query

```python
flt = models.Filter(
    must=[
        models.FieldCondition(key="metadata.tenant_id", match=models.MatchValue(value="acme")),
        models.FieldCondition(key="metadata.locale",    match=models.MatchAny(any=["en", "fr"])),
        models.FieldCondition(key="embedded_at",
                              range=models.DatetimeRange(gte="2026-01-01T00:00:00Z")),
    ],
    must_not=[
        models.FieldCondition(key="metadata.archived", match=models.MatchValue(value=True)),
    ],
)

hits = client.query_points(
    collection_name="lake4rag_chunks",
    query=query_vec,
    using="dense",
    query_filter=flt,
    limit=10,
    with_payload=True,
).points
```

Qdrant performs filter pushdown into HNSW with a *cardinality estimator* — selective filters are basically free, large filters degrade gracefully.

---

## 10. Hybrid Search (sparse + dense, native)

```python
hits = client.query_points(
    collection_name="lake4rag_chunks",
    prefetch=[
        models.Prefetch(query=dense_vec, using="dense", limit=50),
        models.Prefetch(
            query=models.SparseVector(indices=ids, values=vals),
            using="bm25", limit=50,
        ),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=10,
).points
```

`Fusion.RRF` (reciprocal rank fusion) and `Fusion.DBSF` (distribution-based score fusion) are server-side. No client-side merging needed.

---

## 11. Pricing / Capacity

### Self-hosted (Apache 2.0)

| Workload | Hardware |
|---|---|
| 5 M vectors @ 1536-d, scalar quant | 1 node, 8 vCPU, 32 GB RAM |
| 50 M vectors @ 1536-d, binary quant + on-disk | 3 nodes, 16 vCPU, 64 GB RAM each |
| 500 M+ | Cluster of 6+ nodes; consider sharding by tenant |

### Qdrant Cloud (managed) — 2026 list

- **Free**: 1 GB RAM, 4 GB disk — toy.
- **Hybrid Cloud / BYOC**: ~$0.014 / vCPU-hour, $0.005 / GB-RAM-hour, $0.10 / GB-month disk (region-dependent).
- **Managed Cluster**: 2 vCPU / 8 GB / 32 GB disk ≈ $0.30 / hour ≈ $220 / mo.
- **Quantization** is free and dramatically reduces required RAM.

---

## 12. Suitability for Lake4Rag

**Use Qdrant when…**

- You want best-in-class UPSERT/DELETE ergonomics with the simplest sink code.
- Hybrid search (sparse + dense) is a hard requirement.
- Multi-tenant payload pre-filtering at ANN time is critical.
- You need a fast in-memory test harness (CI sinks).
- The customer is willing to run a separate vector store (vs colocating in Postgres / Mongo).

**Avoid when…**

- The customer has zero appetite for managing one more service and isn't on Qdrant Cloud.
- They want SQL joins between vectors and operational tables.

---

## 13. Sample QdrantSink (skeleton)

```python
"""lake4rag/sinks/qdrant.py — illustrative."""
from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import polars as pl
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink

_NS = uuid.NAMESPACE_OID


def _id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


@register_sink("qdrant")
class QdrantSink(BaseSink):
    name = "qdrant"

    def __init__(
        self,
        *,
        url: str | None = None,
        host: str | None = None,
        api_key: str | None = None,
        collection: str = "lake4rag_chunks",
        prefer_grpc: bool = True,
        distance: str = "cosine",
        on_disk: bool = True,
        scalar_quant: bool = True,
    ) -> None:
        self._client = QdrantClient(
            url=url, host=host, api_key=api_key, prefer_grpc=prefer_grpc, timeout=60,
        )
        self._collection = collection
        self._distance = {
            "cosine": models.Distance.COSINE,
            "l2":     models.Distance.EUCLID,
            "dot":    models.Distance.DOT,
        }[distance]
        self._on_disk = on_disk
        self._scalar_quant = scalar_quant

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            native_hybrid_search=True,
            nested_metadata=True,
            recommended_batch_size=1_024,
            max_batch_size=4_096,
        )

    def ensure_schema(self, *, dim: int) -> None:
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=dim, distance=self._distance, on_disk=self._on_disk,
            ),
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, quantile=0.99, always_ram=True,
                )
            ) if self._scalar_quant else None,
        )
        for field, t in [
            ("chunk_id", models.PayloadSchemaType.KEYWORD),
            ("doc_id",   models.PayloadSchemaType.KEYWORD),
            ("metadata.tenant_id", models.PayloadSchemaType.KEYWORD),
        ]:
            try:
                self._client.create_payload_index(self._collection, field, t)
            except UnexpectedResponse:
                pass

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        points = [
            models.PointStruct(
                id=_id(r["chunk_id"]),
                vector=list(r["vector"]),
                payload={
                    "chunk_id": r["chunk_id"],
                    "doc_id":   r.get("doc_id"),
                    "text":     r.get("text"),
                    "model":    r.get("model"),
                    "content_hash": r.get("content_hash"),
                    "embedded_at":  r.get("embedded_at"),
                    "metadata": r.get("metadata") or {},
                },
            )
            for r in rows.iter_rows(named=True)
        ]
        try:
            self._client.upsert(self._collection, points=points, wait=False)
        except ResponseHandlingException as e:
            raise TransientSinkError(str(e)) from e
        except Exception as e:
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=len(points))

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        ids = [_id(cid) for cid in chunk_ids]
        self._client.delete(
            self._collection,
            points_selector=models.PointIdsList(points=ids),
            wait=True,
        )
        return SinkWriteResult(n_deleted=len(ids))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        must = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filter_dict.items()
        ]
        self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=must)),
        )
        return SinkWriteResult(n_deleted=-1)   # Qdrant doesn't return the count

    def health_check(self) -> bool:
        try:
            self._client.get_collections()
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

| Workload | Numbers (single node, 8 vCPU / 32 GB / NVMe, 1536-dim) |
|---|---|
| HNSW build | ~30 k vectors/s |
| Single-vector ANN @ k=10 | 1–3 ms p95 (in-RAM, scalar quant) |
| QPS at recall 0.95 | 4 000 – 12 000 |
| `upsert` over gRPC (1024/batch) | ~20 000 vectors/s |
| `upsert` over REST (1024/batch) | ~6 000 vectors/s |
| Filter-aware ANN (10% selectivity) | ~1.2× slower than unfiltered |

Numbers track Qdrant's own [public benchmarks](https://qdrant.tech/benchmarks/) (2026).

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (point ID = uuid5 of chunk_id). |
| Bulk DELETE BY ID | Yes. |
| DELETE BY filter | Yes — best-in-class. |
| Metadata pre-filter in ANN | Yes (`Filter`). |
| Nested metadata | Yes (dotted-path payload). |
| Hybrid (sparse + dense) | Yes — native, server-side fusion. |
| Server-side embedding | Optional (FastEmbed integration in client). |
| Multi-tenant | Strong (filter or partition by tenant). |
| Streaming sync throughput | Excellent. |

---

## References

- Qdrant docs (Points / `upsert`) — <https://qdrant.tech/documentation/manage-data/points/>
- Hybrid queries — <https://qdrant.tech/documentation/concepts/hybrid-queries/>
- Payload + filtering — <https://qdrant.tech/documentation/concepts/payload/>
- Quantization — <https://qdrant.tech/documentation/guides/quantization/>
- `qdrant-client` Python docs — <https://python-client.qdrant.tech/>
- Qdrant benchmarks — <https://qdrant.tech/benchmarks/>
- Qdrant Cloud pricing — <https://qdrant.tech/pricing/>
