# Pinecone — Sink

> **TL;DR for Lake4Rag.** Pinecone is the simplest production vector DB to operate (because you don't operate it). UPSERT and DELETE are first-class HTTP/gRPC endpoints, namespaces give us free multi-tenancy, and the Serverless tier has effectively zero idle cost. The trade-offs: managed only (no self-host), proprietary protocol, vendor lock-in, and pricing that climbs steeply at >10 M vectors. Recommended Lake4Rag tier-1 sink for SaaS customers — not for on-prem / sovereign data deployments.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Service | Pinecone (managed-only, multi-cloud: AWS, GCP, Azure) |
| Latest Python SDK | **pinecone (formerly pinecone-client) 9.x** (2026; v8.1.0 GA Feb 2026, v9.0.0 on PyPI) |
| Default API version | `2025-10` (server) |
| Plugin packages | `pinecone-plugin-inference` (server-side embeddings), `pinecone-plugin-records` (auto-embed), `pinecone-plugin-assistant` |
| License (SDK) | Apache 2.0 |
| Server | Closed-source / proprietary |
| Docs | <https://docs.pinecone.io/> |
| Cloud | AWS, GCP, Azure (per region) |

### Install

```bash
# v8/v9 unified package: install just `pinecone`, NOT `pinecone-client`
pip install "pinecone>=8.0,<10"

# Optional: server-side embedding inference
pip install "pinecone-plugin-inference>=2.0"

# Async support
pip install "pinecone[async]>=8.0"

# gRPC for higher upsert throughput
pip install "pinecone[grpc]>=8.0"
```

> **Migration note.** The legacy `pinecone-client` package was renamed to `pinecone` starting with v6. Always pin the new name.

---

## 2. Architecture

- **Two flavours of indexes:**
  1. **Serverless** (recommended default): pay-per-storage + pay-per-read/write-unit, scale to zero, multi-tenant under the hood.
  2. **Pod-based** (legacy / dedicated): you pick `s1`, `p1`, `p2` pods + replicas; predictable latency.
- **Multi-cloud, multi-region.** Each index lives in one region (e.g. `aws-us-east-1`); cross-region replication is opt-in.
- **Namespaces.** Logical partitions inside an index, free, used for multi-tenancy. Always use them.
- **Auto-routing for filters and metadata.** Pinecone indexes filterable metadata automatically (tagged in 2025-10 schema).
- **Hybrid indexes.** Dense + sparse vectors in one index; supported on serverless since 2024-10.
- **Server-side embedding.** With `inference` plugin you can push raw text and Pinecone runs an embedding model (Cohere, OpenAI, Pinecone-hosted) — Lake4Rag normally does this client-side, but it's an option.

---

## 3. Connection & Auth

```python
import os
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"],
    source_tag="lake4rag",        # show up in dashboards / quotas
)

# Async variant
from pinecone import PineconeAsyncio
async with PineconeAsyncio(api_key=...) as pc_async:
    ...
```

### Auth modes

| Mode | Notes |
|---|---|
| API key | Default. Generated per project; scope to `read`, `write`, `admin`. |
| Service accounts | Org-level identity (RBAC since 2025). |
| AWS PrivateLink / GCP Private Service Connect | Available on Enterprise tier. |

---

## 4. Index Creation

```python
pc.create_index(
    name="lake4rag-chunks",
    dimension=1536,
    metric="cosine",                 # cosine | dotproduct | euclidean
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    deletion_protection="enabled",   # avoid accidental drops
    tags={"environment": "prod", "owner": "lake4rag"},
)

# Wait until ready
import time
while not pc.describe_index("lake4rag-chunks").status["ready"]:
    time.sleep(1)

index = pc.Index("lake4rag-chunks")
```

For a hybrid (sparse + dense) index:

```python
from pinecone import VectorType

pc.create_index(
    name="lake4rag-hybrid",
    dimension=1536,
    metric="dotproduct",            # required for hybrid
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    vector_type=VectorType.DENSE,   # but allow sparse alongside on serverless
)
```

(Pure-sparse-only indexes also exist via `vector_type="sparse"`.)

### Namespaces (multi-tenancy)

```python
# Auto-created on first upsert; explicit pre-create from 2025-10:
ns = index.create_namespace(
    name="tenant_acme",
    schema={"fields": {"document_id": {"filterable": True}}},
)
```

---

## 5. Insert API

There is no separate "insert" — `upsert` is the only write path.

---

## 6. **UPSERT API**

```python
index.upsert(
    vectors=[
        {
            "id": "doc1::chunk1",
            "values": [0.1, 0.2, ...],
            "metadata": {
                "doc_id": "doc1",
                "text": "...",
                "model": "text-embedding-3-small",
                "embedded_at": "2026-05-15T01:00:00Z",
                "tags": ["faq", "billing"],
            },
        },
    ],
    namespace="tenant_acme",
    batch_size=100,
)
```

`batch_size` is a **client-side** chunking hint — the SDK splits one logical call into N HTTP requests. Set it to 100 for serverless, 200–500 for pod-based.

### Hybrid upsert (dense + sparse)

```python
index.upsert(
    vectors=[
        {
            "id": "doc1::chunk1",
            "values": dense_vec,            # dense
            "sparse_values": {              # sparse
                "indices": [12, 4501, 9912],
                "values":  [0.81, 0.42, 0.12],
            },
            "metadata": {...},
        },
    ],
    namespace="tenant_acme",
)
```

### Async upsert

```python
async with pc_async.IndexAsyncio(host=index_host) as idx:
    await idx.upsert(vectors=batch, namespace="tenant_acme")
```

### Limits

- Single `upsert` request: **2 MB** payload (serverless). The SDK splits transparently.
- Per vector record: ≤ 40 KB metadata.
- Hard ID length: 512 ASCII chars.
- ID character set: ASCII (no UTF-8). Lake4Rag already produces safe `chunk_id`s.

---

## 7. **DELETE API**

```python
index.delete(ids=["doc1::chunk1", "doc1::chunk2"], namespace="tenant_acme")

index.delete(
    filter={"doc_id": {"$eq": "doc1"}},   # serverless filter-based delete
    namespace="tenant_acme",
)

index.delete(delete_all=True, namespace="tenant_acme")
```

Serverless **does not yet** support `delete-by-filter` for arbitrary filters in all regions — verify in `describe_index_stats()` before relying on it. Pod-based always supports it. Lake4Rag should advertise `native_delete_by_filter=True` only when the index reports the capability.

---

## 8. Batch Limits & Optimal Sizes

| Knob | Serverless | Pod-based |
|---|---|---|
| Max payload per request | 2 MB | 4 MB |
| Sweet-spot batch | 100 | 200–500 |
| Max namespaces / index | 100 000 | 100 000 |
| Max vectors / namespace | 10 M (soft) | depends on pod size |
| Max dim | 20 000 | 20 000 |

`SinkCapabilities`: `recommended_batch_size = 100`, `max_batch_size = 1_000` (above 1 000 the SDK fragments anyway).

---

## 9. Filter / Metadata Query Syntax

Pinecone uses a Mongo-style filter language:

```python
{
    "$and": [
        {"tenant_id": {"$eq": "acme"}},
        {"locale":   {"$in": ["en", "fr"]}},
        {"embedded_at": {"$gte": "2026-01-01T00:00:00Z"}},
    ],
    "archived": {"$ne": True},
}
```

Operators: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or`, `$exists`. Strings, numbers, booleans, lists. **No nested objects** — flatten metadata before upsert.

```python
res = index.query(
    namespace="tenant_acme",
    vector=query_vec,
    top_k=10,
    include_values=False,
    include_metadata=True,
    filter={"locale": {"$eq": "en"}},
)
```

---

## 10. Hybrid Search

Pinecone’s native sparse/dense hybrid: pass both fields, let server fuse via dot-product on the merged record. For more advanced fusion, run two queries and merge with RRF client-side, or use the `query_namespaces` helper that scores across namespaces.

```python
res = index.query(
    namespace="tenant_acme",
    vector=dense_vec,
    sparse_vector={"indices": [...], "values": [...]},
    top_k=10,
    alpha=0.5,                # convex blend dense vs sparse
)
```

---

## 11. Pricing (2026 list, US-east)

### Serverless

- **Storage:** ~$0.33 / GB-month (1 KB ≈ 1 vector at 1536 dims).
- **Reads:** ~$8.25 / 1 M Read Units (1 RU ≈ 1 vector returned).
- **Writes:** ~$2 / 1 M Write Units (1 WU ≈ 1 vector upsert).
- **Free tier:** 1 starter project, generous monthly RU/WU credits.

### Pod-based (legacy)

- `s1` storage-optimized: ~$0.10 / hour (~$73 / mo per pod).
- `p1` performance: ~$0.25 / hour.
- `p2` high-perf: ~$0.50 / hour.
- Replicas multiply the cost.

For 10 M × 1536-dim with moderate query traffic, serverless typically lands $200–$600 / month.

---

## 12. Suitability for Lake4Rag

**Use Pinecone when…**

- Customer wants zero ops surface.
- Multi-tenant SaaS where namespaces map to tenants.
- Variable / spiky workloads (serverless scales to zero).
- They’re already on AWS/GCP/Azure and prefer managed services.

**Avoid when…**

- On-prem, sovereign data, or air-gapped requirement.
- Hot path of >100 M vectors at high QPS (cost climbs faster than self-hosted alternatives).
- They need free, fully OSS deployment for redistribution.

---

## 13. Sample PineconeSink (skeleton)

```python
"""lake4rag/sinks/pinecone.py — illustrative."""
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import polars as pl
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import (
    PineconeException, PineconeApiException, PineconeProtocolError,
)

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("pinecone")
class PineconeSink(BaseSink):
    name = "pinecone"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        index_name: str = "lake4rag-chunks",
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "cosine",
        namespace: str = "default",
        deletion_protection: str = "enabled",
    ) -> None:
        self._pc = Pinecone(
            api_key=api_key or os.environ["PINECONE_API_KEY"],
            source_tag="lake4rag",
        )
        self._index_name = index_name
        self._cloud = cloud
        self._region = region
        self._metric = metric
        self._namespace = namespace
        self._deletion_protection = deletion_protection
        self._index = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,    # serverless: depends on region
            nested_metadata=False,           # Pinecone metadata is flat
            recommended_batch_size=100,
            max_batch_size=1_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        existing = {i.name for i in self._pc.list_indexes()}
        if self._index_name not in existing:
            self._pc.create_index(
                name=self._index_name,
                dimension=dim,
                metric=self._metric,
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
                deletion_protection=self._deletion_protection,
                tags={"managed_by": "lake4rag"},
            )
            while not self._pc.describe_index(self._index_name).status["ready"]:
                time.sleep(0.5)
        self._index = self._pc.Index(self._index_name)

    def _ensure_index(self):
        if self._index is None:
            self._index = self._pc.Index(self._index_name)
        return self._index

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        idx = self._ensure_index()
        vectors = [
            {
                "id": r["chunk_id"],
                "values": list(r["vector"]),
                "metadata": _flatten_metadata(r),
            }
            for r in rows.iter_rows(named=True)
        ]
        try:
            idx.upsert(vectors=vectors, namespace=self._namespace, batch_size=100)
        except PineconeProtocolError as e:
            raise TransientSinkError(str(e)) from e
        except PineconeApiException as e:
            if e.status in (429, 500, 502, 503, 504):
                raise TransientSinkError(str(e)) from e
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=len(vectors))

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        idx = self._ensure_index()
        idx.delete(ids=list(chunk_ids), namespace=self._namespace)
        return SinkWriteResult(n_deleted=len(chunk_ids))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        idx = self._ensure_index()
        idx.delete(filter={k: {"$eq": v} for k, v in filter_dict.items()},
                   namespace=self._namespace)
        return SinkWriteResult(n_deleted=-1)   # Pinecone doesn't return count

    def health_check(self) -> bool:
        try:
            self._pc.describe_index(self._index_name)
            return True
        except PineconeException:
            return False

    def close(self) -> None:
        # Pinecone client uses requests/HTTP; nothing to close
        pass


def _flatten_metadata(r: dict) -> dict[str, Any]:
    """Pinecone disallows nested objects. Flatten dotted keys."""
    out: dict[str, Any] = {
        "doc_id": r.get("doc_id"),
        "text":   r.get("text"),
        "model":  r.get("model"),
        "content_hash": r.get("content_hash"),
        "embedded_at":  str(r.get("embedded_at")) if r.get("embedded_at") else None,
    }
    for k, v in (r.get("metadata") or {}).items():
        if isinstance(v, (str, int, float, bool, list)):
            out[k] = v
        else:
            out[k] = str(v)
    return {k: v for k, v in out.items() if v is not None}
```

---

## 14. Performance

| Workload | Numbers (Serverless, AWS us-east-1) |
|---|---|
| Cold start | < 1 s in 2026 (was 5–10 s in 2024) |
| Single vector query | 25–60 ms p95 |
| QPS at recall ≥ 0.95 | Scales with parallel reads, no per-pod cap |
| `upsert` 100/batch | ~500–1 500 vectors/s steady |
| `delete` 1 000 ids | <500 ms |

Pod-based clusters can push 10–20 k vectors/s on `p1` if you pre-provision replicas.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (id-based). |
| Bulk DELETE BY ID | Yes. |
| DELETE BY filter | Yes (region/index dependent on serverless). |
| Metadata pre-filter in ANN | Yes. |
| Nested metadata | **No** (flat only) — sink must flatten. |
| Hybrid (sparse + dense) | Yes (single-index hybrid records). |
| Server-side embedding | Yes via `inference` plugin. |
| Multi-tenant | Excellent (namespaces). |
| Streaming sync throughput | Adequate; limited by API rate limits. |

---

## References

- Pinecone docs root — <https://docs.pinecone.io/>
- Upsert reference — <https://docs.pinecone.io/reference/api/2025-01/data-plane/upsert>
- Manage namespaces — <https://docs.pinecone.io/guides/manage-data/manage-namespaces>
- Hybrid records (sparse + dense) — <https://docs.pinecone.io/guides/data/upsert-sparse-dense-vectors>
- Serverless pricing — <https://www.pinecone.io/pricing/>
- pinecone-python-client — <https://github.com/pinecone-io/pinecone-python-client>
- Migration v3 → v8 — <https://docs.pinecone.io/release-notes>
