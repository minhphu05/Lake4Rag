# Weaviate — Sink

> **TL;DR for Lake4Rag.** Weaviate is the most "RAG-native" of the bunch — built-in hybrid (BM25 + vector), modular vectorizer/reranker/generator pipelines, and a clean `collection.data.insert(..., uuid=...)` semantic that doubles as upsert. The v4 client (gRPC + Python typed) is a major step up over v3. Best when the customer wants the DB to also handle embedding, reranking, or even generative answer composition. Recommended Lake4Rag tier-2 sink, behind pgvector and Qdrant for v0.1.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest server | **Weaviate 1.34.x** (2026-Q2; v4 client requires server ≥ 1.23.7) |
| Latest Python client | **weaviate-client 4.20.x** (Mar 2026) |
| License | **BSD 3-Clause** (server) / **BSD 3-Clause** (client) — Lake4Rag friendly |
| Repo | <https://github.com/weaviate/weaviate> |
| Python repo | <https://github.com/weaviate/weaviate-python-client> |
| Docs | <https://weaviate.io/developers/weaviate> |
| Cloud | Weaviate Cloud (serverless + dedicated) |
| Stars | ~13k |
| Written in | Go |

### Install

```bash
pip install "weaviate-client>=4.20,<5"

# Run server in Docker (with vectorizer modules baked in)
docker run -d --name weaviate -p 8080:8080 -p 50051:50051 \
    -e ENABLE_API_BASED_MODULES=true \
    -e DEFAULT_VECTORIZER_MODULE=none \
    -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
    -v weaviate_data:/var/lib/weaviate \
    semitechnologies/weaviate:1.34.0
```

> **gRPC is mandatory in v4.** Port 50051 must be open.

---

## 2. Architecture

- **Single Go binary**, gRPC + REST + GraphQL endpoints.
- Storage: LSM (custom), with HNSW + flat + dynamic indexes per collection.
- **Modules** plug in vectorizers (`text2vec-openai`, `text2vec-cohere`, `multi2vec-google-gemini`, `text2vec-transformers`, etc.), rerankers (`reranker-cohere`, `reranker-voyageai`), and generators (`generative-openai`, `generative-anthropic`).
- **Multi-tenancy** is first-class via *tenants* (logical sub-collections); each tenant gets its own HNSW index.
- **Replication** with Raft (since 1.25); horizontal sharding by collection.
- **Sparse-aware hybrid** is built into the query API.

---

## 3. Connection & Auth

```python
import os
import weaviate
from weaviate.classes.init import Auth

# Local
client = weaviate.connect_to_local()

# Weaviate Cloud
client = weaviate.connect_to_weaviate_cloud(
    cluster_url=os.environ["WCS_URL"],
    auth_credentials=Auth.api_key(os.environ["WCS_API_KEY"]),
    headers={
        "X-OpenAI-Api-Key": os.environ.get("OPENAI_API_KEY"),  # passes through to module
    },
)

# Custom self-hosted with HTTP+gRPC
client = weaviate.connect_to_custom(
    http_host="weaviate.example.com",
    http_port=8080,
    http_secure=True,
    grpc_host="weaviate.example.com",
    grpc_port=50051,
    grpc_secure=True,
    auth_credentials=Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
)

# Always close (or use as context manager)
with client:
    ...
```

---

## 4. Collections (formerly Classes)

```python
from weaviate.classes.config import Configure, DataType, Property, Tokenization

with client:
    client.collections.create(
        name="Lake4ragChunks",
        description="Lake4Rag Gold table mirror",
        vectorizer_config=Configure.Vectorizer.none(),  # we BYO embeddings
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=Configure.VectorDistances.COSINE,
            ef_construction=128, max_connections=16,
            quantizer=Configure.VectorIndex.Quantizer.bq(),  # binary quant — saves 32x RAM
        ),
        inverted_index_config=Configure.inverted_index(
            bm25_b=0.75, bm25_k1=1.2, index_property_length=True,
        ),
        properties=[
            Property(name="chunk_id", data_type=DataType.TEXT,
                     skip_vectorization=True, tokenization=Tokenization.FIELD,
                     index_filterable=True),
            Property(name="doc_id",   data_type=DataType.TEXT,
                     skip_vectorization=True, index_filterable=True),
            Property(name="text",     data_type=DataType.TEXT,
                     index_searchable=True),                # BM25 indexable
            Property(name="model",    data_type=DataType.TEXT,
                     skip_vectorization=True),
            Property(name="content_hash", data_type=DataType.TEXT,
                     skip_vectorization=True),
            Property(name="embedded_at",  data_type=DataType.DATE,
                     index_filterable=True, index_range_filters=True),
            Property(name="metadata", data_type=DataType.OBJECT,
                     nested_properties=[
                         Property(name="tenant_id", data_type=DataType.TEXT,
                                  index_filterable=True),
                         Property(name="locale",    data_type=DataType.TEXT,
                                  index_filterable=True),
                     ]),
        ],
        multi_tenancy_config=Configure.multi_tenancy(enabled=True, auto_tenant_creation=True),
    )
```

### Multi-tenancy mapped to Lake4Rag

Lake4Rag's `metadata.tenant_id` maps to a Weaviate **tenant** when you enable `multi_tenancy_config`. Each tenant gets isolated storage and an independent HNSW graph — perfect for B2B SaaS.

```python
collection = client.collections.get("Lake4ragChunks")
tenant_collection = collection.with_tenant("acme")
```

---

## 5. Insert API

`insert` is upsert when given an explicit `uuid`:

```python
import uuid
from weaviate.classes.data import DataObject

NS = uuid.NAMESPACE_OID

def w_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(NS, chunk_id))

obj = DataObject(
    uuid=w_uuid("doc1::chunk1"),
    properties={
        "chunk_id": "doc1::chunk1",
        "doc_id":   "doc1",
        "text":     "...",
        "model":    "text-embedding-3-small",
        "embedded_at": datetime.utcnow(),
    },
    vector=[0.1, 0.2, ...],
)

collection.data.insert(
    uuid=obj.uuid, properties=obj.properties, vector=obj.vector,
)
```

For bulk inserts use the **batch context manager** (auto-flushing) or `data.insert_many`.

---

## 6. **UPSERT API**

Two patterns:

### A. `replace` / `update` keyed by UUID (idempotent)

```python
collection.data.replace(
    uuid=w_uuid("doc1::chunk1"),
    properties={...},
    vector=[...],
)
```

`replace` overwrites the entire object; `update` does a partial set. Both raise if the UUID is missing — wrap with insert-on-NotFound for true upsert:

```python
from weaviate.exceptions import UnexpectedStatusCodeException

def upsert_one(chunk_id: str, props: dict, vec: list[float]):
    u = w_uuid(chunk_id)
    try:
        collection.data.replace(uuid=u, properties=props, vector=vec)
    except UnexpectedStatusCodeException as e:
        if e.status_code == 404:
            collection.data.insert(uuid=u, properties=props, vector=vec)
        else:
            raise
```

### B. **Batched upsert** via dynamic batch (preferred)

```python
with collection.batch.dynamic() as batch:
    for r in batch_rows:
        batch.add_object(
            uuid=w_uuid(r["chunk_id"]),
            properties={
                "chunk_id": r["chunk_id"],
                "doc_id":   r["doc_id"],
                "text":     r["text"],
                "model":    r["model"],
                "embedded_at": r["embedded_at"],
                "metadata": r["metadata"],
            },
            vector=list(r["vector"]),
        )

# Inspect failed objects after the `with` block
errors = collection.batch.failed_objects
```

The dynamic batcher **upserts**: an `add_object` with the same UUID overwrites the existing row. v4.20 added `collection.data.ingest(...)` (server-side batching, lower client memory) for very large pipelines.

---

## 7. **DELETE API**

```python
import uuid

collection.data.delete_by_id(uuid=w_uuid("doc1::chunk1"))

# Many at once
collection.data.delete_many(
    where=Filter.by_id().contains_any([w_uuid(c) for c in chunk_ids]),
)

# By metadata filter
from weaviate.classes.query import Filter
collection.data.delete_many(
    where=Filter.by_property("metadata.tenant_id").equal("acme"),
)
```

`delete_many` returns `{"matches": N, "successful": N, "failed": N}`.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Recommended batch size (`dynamic`) | 100 – 200 |
| Max objects per `data.ingest` request | 10 000 (server hardens at 100 000) |
| Max gRPC message | 32 MB default (configurable `LIMIT_RESOURCES`) |
| Soft per-collection size | 100 M (multi-tenant: 100 M / tenant) |

`SinkCapabilities`: `recommended_batch_size = 200`, `max_batch_size = 1_000`.

---

## 9. Filter / Metadata Query

```python
from weaviate.classes.query import Filter, MetadataQuery

flt = (
    Filter.by_property("metadata.tenant_id").equal("acme")
    & Filter.by_property("metadata.locale").contains_any(["en", "fr"])
    & Filter.by_property("embedded_at").greater_or_equal(datetime(2026, 1, 1))
)

hits = collection.query.near_vector(
    near_vector=query_vec,
    limit=10,
    filters=flt,
    return_properties=["chunk_id", "text"],
    return_metadata=MetadataQuery(distance=True, score=True),
)
```

Filter operators: `equal`, `not_equal`, `greater_than`, `greater_or_equal`, `less_than`, `less_or_equal`, `contains_any`, `contains_all`, `is_none`, `like`. They support nested object properties out of the box.

---

## 10. Hybrid Search (built-in)

```python
res = collection.query.hybrid(
    query="how to refund",
    vector=dense_vec,                 # optional; if omitted Weaviate vectorizes
    alpha=0.5,                        # 0 = pure BM25, 1 = pure vector
    fusion_type=HybridFusion.RELATIVE_SCORE,   # or .RANKED
    limit=10,
    filters=flt,
    return_properties=["chunk_id", "text"],
)
```

Hybrid is a single API call — no manual RRF needed. Combine with rerankers (`rerank=Rerank(prop="text", query="...")`) and generators (`.generate.near_vector(..., grouped_task=...)`) for full RAG pipelines.

---

## 11. Pricing / Capacity

### Self-hosted

- 8 vCPU / 32 GB / NVMe holds ~10 M × 1536-dim with HNSW + binary quant.
- Multi-tenant: each tenant ≈ 10 MB overhead → support 10 k+ tenants per node before fragmenting indexes.

### Weaviate Cloud (managed)

- **Sandbox** free (limited time).
- **Standard / Enterprise** pricing per (storage, queries, replicas). Approx $0.095/hr/M vectors; reach out for SAML/SSO.
- **Serverless** introduced 2025 — pay per Active Memory + reads.

---

## 12. Suitability for Lake4Rag

**Use Weaviate when…**

- Customer wants RAG-native features (vectorizer / reranker / generator) without gluing them.
- Hybrid (BM25 + vector) is a hard requirement and they want one knob (`alpha`) instead of writing RRF.
- Multi-tenancy is hot — Weaviate's tenant model is the cleanest in this report.
- They want server-side embeddings to keep client simple.

**Avoid when…**

- They've already standardized on a SQL store (use pgvector).
- They need very-low-overhead Python testing — Weaviate has no in-process / embedded mode (Chroma or Qdrant Lite are easier).

---

## 13. Sample WeaviateSink (skeleton)

```python
"""lake4rag/sinks/weaviate.py — illustrative."""
from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from typing import Any

import polars as pl
import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter
from weaviate.exceptions import (
    UnexpectedStatusCodeException, WeaviateConnectionError, WeaviateGRPCBatchError,
)

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink

_NS = uuid.NAMESPACE_OID


def _uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


@register_sink("weaviate")
class WeaviateSink(BaseSink):
    name = "weaviate"

    def __init__(
        self,
        *,
        cluster_url: str | None = None,
        api_key: str | None = None,
        collection: str = "Lake4ragChunks",
        distance: str = "cosine",
        binary_quant: bool = True,
    ) -> None:
        if cluster_url:
            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=cluster_url,
                auth_credentials=Auth.api_key(api_key or os.environ["WCS_API_KEY"]),
            )
        else:
            self._client = weaviate.connect_to_local()
        self._collection_name = collection
        self._distance = {
            "cosine":  Configure.VectorDistances.COSINE,
            "l2":      Configure.VectorDistances.L2_SQUARED,
            "dot":     Configure.VectorDistances.DOT,
        }[distance]
        self._binary_quant = binary_quant

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            native_hybrid_search=True,
            nested_metadata=True,
            recommended_batch_size=200,
            max_batch_size=1_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        if self._client.collections.exists(self._collection_name):
            return
        self._client.collections.create(
            name=self._collection_name,
            vectorizer_config=Configure.Vectorizer.none(),
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=self._distance,
                quantizer=Configure.VectorIndex.Quantizer.bq() if self._binary_quant else None,
            ),
            properties=[
                Property(name="chunk_id", data_type=DataType.TEXT, index_filterable=True),
                Property(name="doc_id",   data_type=DataType.TEXT, index_filterable=True),
                Property(name="text",     data_type=DataType.TEXT, index_searchable=True),
                Property(name="model",    data_type=DataType.TEXT),
                Property(name="content_hash", data_type=DataType.TEXT),
                Property(name="embedded_at",  data_type=DataType.DATE,
                         index_filterable=True, index_range_filters=True),
                Property(name="metadata", data_type=DataType.OBJECT,
                         nested_properties=[
                             Property(name="tenant_id", data_type=DataType.TEXT,
                                      index_filterable=True),
                         ]),
            ],
            multi_tenancy_config=Configure.multi_tenancy(enabled=False),
        )

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        coll = self._client.collections.get(self._collection_name)
        try:
            with coll.batch.dynamic() as batch:
                for r in rows.iter_rows(named=True):
                    batch.add_object(
                        uuid=_uuid(r["chunk_id"]),
                        properties={
                            "chunk_id": r["chunk_id"],
                            "doc_id":   r.get("doc_id"),
                            "text":     r.get("text"),
                            "model":    r.get("model"),
                            "content_hash": r.get("content_hash"),
                            "embedded_at":  r.get("embedded_at"),
                            "metadata":     r.get("metadata") or {},
                        },
                        vector=list(r["vector"]),
                    )
            failed = len(coll.batch.failed_objects or [])
        except WeaviateGRPCBatchError as e:
            raise TransientSinkError(str(e)) from e
        except WeaviateConnectionError as e:
            raise TransientSinkError(str(e)) from e
        except Exception as e:
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=rows.height - failed)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        coll = self._client.collections.get(self._collection_name)
        ids = [_uuid(c) for c in chunk_ids]
        res = coll.data.delete_many(where=Filter.by_id().contains_any(ids))
        return SinkWriteResult(n_deleted=res.successful)

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        coll = self._client.collections.get(self._collection_name)
        flt = None
        for k, v in filter_dict.items():
            cond = Filter.by_property(k).equal(v)
            flt = cond if flt is None else flt & cond
        res = coll.data.delete_many(where=flt)
        return SinkWriteResult(n_deleted=res.successful)

    def health_check(self) -> bool:
        try:
            return self._client.is_ready()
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

| Workload | Numbers (single 8-vCPU / 32-GB Weaviate node, 1536-dim, BQ enabled) |
|---|---|
| HNSW build (1 M) | ~10 min |
| Single ANN query | 4–10 ms p95 |
| QPS @ recall 0.95 | 1 500 – 4 000 |
| Hybrid query (alpha=0.5) | 8–15 ms p95 |
| Batch upsert (200/batch) | ~6 000 vectors/s |

Weaviate's Binary Quantization (BQ) reduces RAM ≈ 32× with re-rank step, recall typically stays above 0.92.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (UUID5 from `chunk_id`). |
| Bulk DELETE BY ID | Yes (`Filter.by_id().contains_any(...)`). |
| DELETE BY filter | Yes — fluent filter API. |
| Metadata pre-filter in ANN | Yes; nested object filters supported. |
| Nested metadata | Yes — `DataType.OBJECT` with declared nested properties. |
| Hybrid (sparse + dense) | Yes — best built-in API. |
| Server-side embedding | Yes (modules) — optional. |
| Multi-tenant | Excellent (native tenants). |
| Streaming sync throughput | Good with dynamic batcher. |

---

## References

- Weaviate docs — <https://weaviate.io/developers/weaviate>
- Python client v4 — <https://weaviate.io/developers/weaviate/client-libraries/python>
- v3→v4 migration — <https://weaviate.io/developers/weaviate/client-libraries/python/v3_v4_migration>
- Hybrid query — <https://weaviate.io/developers/weaviate/api/grpc/search/hybrid>
- Multi-tenancy — <https://weaviate.io/developers/weaviate/manage-data/multi-tenancy>
- Quantization (BQ / SQ / PQ) — <https://weaviate.io/developers/weaviate/configuration/compression>
- Releases — <https://github.com/weaviate/weaviate-python-client/releases>
- Cloud pricing — <https://weaviate.io/pricing>
