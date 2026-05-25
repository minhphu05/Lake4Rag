# Chroma — Sink

> **TL;DR for Lake4Rag.** Chroma is the developer-friendly entry point: zero ops in embedded mode, drop-in `collection.upsert(...)` keyed by string ID, and a docs-first ergonomic API. We recommend it as the **default sink for prototyping, tutorials, and CI tests**, plus the small-team self-host path. For production with >50 M vectors or strict SLAs, Lake4Rag users should graduate to pgvector / Qdrant / Milvus.

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest version | **chromadb 1.5.x** (2026; `1.5.3` confirmed; image tag `chromadb/chroma:1.5.3`) |
| License | **Apache 2.0** — Lake4Rag friendly |
| Repo | <https://github.com/chroma-core/chroma> |
| Python SDK | `chromadb` |
| Cloud | **Chroma Cloud** (managed, GA 2025) |
| Stars | ~17k |
| Written in | Rust + Python |
| Default index | HNSW (with optional SPANN since 1.5) |

### Install

```bash
# In-process / embedded (default)
pip install "chromadb>=1.5,<2"

# Pure thin client (talks to a server, no on-disk store)
pip install "chromadb-client>=1.5"

# Server (Docker)
docker run -d --name chroma -p 8000:8000 -v chroma_data:/data \
    chromadb/chroma:1.5.3
```

---

## 2. Architecture

Three deploy modes:

1. **Ephemeral (in-memory)** — `chromadb.EphemeralClient()`. Cleared on process exit. Best for unit tests.
2. **Persistent (embedded)** — `chromadb.PersistentClient(path="./chroma")`. Single-process, single-host, SQLite-backed. Great for prototypes and small servers.
3. **HTTP server** — `chromadb.HttpClient(host=..., port=...)` against a Docker / K8s deployment. Multi-process, can host multiple databases.

Plus **Chroma Cloud** (managed, multi-tenant) which uses the same `CloudClient` API.

- Indexes: HNSW (default), Flat, SPANN for >100M.
- Storage: SQLite for metadata + tenant-aware on-disk segments for vectors.
- Filtering: Mongo-style `where` clause + content-aware `where_document`.
- No native sparse/hybrid as of 1.5; it's a docs-and-prototyping-first design.

---

## 3. Connection & Auth

```python
import chromadb
from chromadb.config import Settings

# Embedded
client = chromadb.PersistentClient(path="./lake4rag_chroma")

# HTTP
client = chromadb.HttpClient(
    host="chroma.example.com", port=8000, ssl=True,
    headers={"Authorization": "Bearer " + os.environ["CHROMA_API_KEY"]},
    settings=Settings(anonymized_telemetry=False),
)

# Async HTTP (1.5+)
client = await chromadb.AsyncHttpClient(host="...", port=8000)

# Chroma Cloud
client = chromadb.CloudClient(
    tenant=os.environ["CHROMA_TENANT"],
    database="lake4rag",
    api_key=os.environ["CHROMA_API_KEY"],
)
```

### Auth modes

| Mode | Notes |
|---|---|
| Token (header) | Default for self-hosted. Configure `CHROMA_SERVER_AUTHN_PROVIDER`. |
| Basic auth | htpasswd-backed. |
| Cloud API key | Chroma Cloud only. |

---

## 4. Collection Creation

```python
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./lake4rag_chroma")

collection = client.get_or_create_collection(
    name="lake4rag_chunks",
    embedding_function=None,             # we BYO embeddings
    metadata={
        "hnsw:space": "cosine",          # cosine | l2 | ip
        "hnsw:M": 16,
        "hnsw:construction_ef": 128,
        "hnsw:search_ef": 64,
    },
)
```

Notes:
- The embedding function attaches at collection creation; passing `None` opts out (Lake4Rag always supplies vectors directly).
- Collection-level configuration is the *only* schema — there is no per-field declaration; metadata fields are inferred.

---

## 5. Insert API

```python
collection.add(
    ids=["doc1::chunk1", "doc1::chunk2"],
    embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
    documents=["chunk text 1", "chunk text 2"],
    metadatas=[
        {"doc_id": "doc1", "tenant_id": "acme"},
        {"doc_id": "doc1", "tenant_id": "acme"},
    ],
)
```

`add` will raise `IDAlreadyExists` on conflict. **Always use `upsert` from Lake4Rag CDF.**

---

## 6. **UPSERT API**

```python
collection.upsert(
    ids=["doc1::chunk1", "doc1::chunk2"],
    embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
    documents=["new text", "new text"],
    metadatas=[
        {"doc_id": "doc1", "tenant_id": "acme"},
        {"doc_id": "doc1", "tenant_id": "acme"},
    ],
)
```

The semantics are exactly what Lake4Rag wants:

> *If an ID is not present, items are created; existing IDs are updated.*

Single call, idempotent, no separate "exists?" check. This is the cleanest upsert in the lineup alongside Qdrant.

### Async upsert (1.5+)

```python
async def upsert_async(coll, batch):
    await coll.upsert(
        ids=[r["chunk_id"] for r in batch],
        embeddings=[r["vector"] for r in batch],
        documents=[r["text"] for r in batch],
        metadatas=[r["metadata"] for r in batch],
    )
```

---

## 7. **DELETE API**

```python
collection.delete(ids=["doc1::chunk1", "doc1::chunk2"])

collection.delete(where={"doc_id": "doc1"})

collection.delete(where={"tenant_id": "acme", "embedded_at": {"$lt": cutoff_iso}})
```

`delete` returns `None` (no count), so the sink should report `n_deleted = len(ids)` for the by-id path and `-1` (or perform a `count()` before/after) for filter-based deletes.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Recommended batch | 100 – 500 |
| Max items per `upsert` request | ~5 000 (server protects via 41 MB body cap) |
| Max metadata size per item | ~32 KB |
| Max documents stored | Practically tens of millions per single-host node |
| Disk per 1 M vectors @ 1536-dim | ~6 GB |

`SinkCapabilities`: `recommended_batch_size = 200`, `max_batch_size = 1_000`.

---

## 9. Filter / Metadata Query

Chroma's `where` is Mongo-flavored:

```python
res = collection.query(
    query_embeddings=[query_vec],
    n_results=10,
    where={
        "$and": [
            {"tenant_id": {"$eq": "acme"}},
            {"locale":    {"$in": ["en", "fr"]}},
            {"embedded_at": {"$gte": "2026-01-01"}},
        ],
    },
    where_document={"$contains": "refund"},   # text-content filter (BM25 hint, not full BM25)
    include=["documents", "metadatas", "distances"],
)
```

Operators: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or`. **No nested objects; flatten metadata** (same constraint as Pinecone).

---

## 10. Hybrid Search

Chroma 1.5 does **not** ship a server-side BM25 + dense fusion. Use `where_document={"$contains": ...}` as a coarse text filter, or layer external BM25 (e.g. `rank_bm25` Python lib) and merge ranks client-side.

If hybrid is mandatory, prefer Qdrant or Weaviate.

---

## 11. Pricing / Capacity

### Self-hosted

- Embedded mode: just disk + RAM in your Lake4Rag worker.
- Docker: 4 vCPU / 16 GB RAM handles ~5–10 M × 1536-dim with HNSW.

### Chroma Cloud

- **Free tier:** 1 GB storage, generous read/write quota.
- **Pay-as-you-go:** roughly $0.06 / GB-month storage + per-query fees.
- **Enterprise:** SAML, SSO, BYOC.

---

## 12. Suitability for Lake4Rag

**Use Chroma when…**

- Local dev / unit tests / Jupyter notebook ergonomics matter.
- The corpus is small to medium (≤ 10 M vectors).
- The team values speed-to-first-query over peak QPS or hybrid search.
- You want a **default sink for the Lake4Rag tutorial** so users can run end-to-end without provisioning anything.

**Avoid when…**

- You need >50 M vectors per node.
- Hybrid (BM25 + dense) is required.
- Strict multi-tenant isolation with thousands of tenants — Chroma's tenant model is lighter than Weaviate's.

---

## 13. Sample ChromaDBSink (skeleton)

```python
"""lake4rag/sinks/chromadb.py — illustrative."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
import chromadb
from chromadb.errors import ChromaError

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("chromadb")
@register_sink("chroma")
class ChromaDBSink(BaseSink):
    name = "chromadb"

    def __init__(
        self,
        *,
        path: str | None = None,
        host: str | None = None,
        port: int = 8000,
        ssl: bool = False,
        api_key: str | None = None,
        cloud_tenant: str | None = None,
        database: str = "lake4rag",
        collection: str = "lake4rag_chunks",
        distance: str = "cosine",
    ) -> None:
        if cloud_tenant:
            self._client = chromadb.CloudClient(
                tenant=cloud_tenant, database=database, api_key=api_key,
            )
        elif host:
            headers = (
                {"Authorization": f"Bearer {api_key}"} if api_key else None
            )
            self._client = chromadb.HttpClient(
                host=host, port=port, ssl=ssl, headers=headers,
            )
        else:
            self._client = chromadb.PersistentClient(path=path or "./lake4rag_chroma")

        self._collection_name = collection
        self._distance = distance
        self._collection = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=False,        # flatten before write
            recommended_batch_size=200,
            max_batch_size=1_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": self._distance, "hnsw:M": 16},
        )

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        if self._collection is None:
            self.ensure_schema(dim=len(rows["vector"][0]))
        records = list(rows.iter_rows(named=True))
        try:
            self._collection.upsert(
                ids=[r["chunk_id"] for r in records],
                embeddings=[list(r["vector"]) for r in records],
                documents=[r.get("text") or "" for r in records],
                metadatas=[_flatten(r) for r in records],
            )
        except ChromaError as e:
            raise TransientSinkError(str(e)) from e
        except Exception as e:
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=len(records))

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        self._collection.delete(ids=list(chunk_ids))
        return SinkWriteResult(n_deleted=len(chunk_ids))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        before = self._collection.count()
        where = {k: {"$eq": v} for k, v in filter_dict.items()}
        if len(where) > 1:
            where = {"$and": [{k: v} for k, v in where.items()]}
        self._collection.delete(where=where)
        after = self._collection.count()
        return SinkWriteResult(n_deleted=max(before - after, 0))

    def health_check(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False

    def close(self) -> None:
        # Persistent and HTTP clients flush on collection writes; nothing to do.
        pass


def _flatten(r: dict) -> dict[str, Any]:
    out: dict[str, Any] = {
        "doc_id":      r.get("doc_id"),
        "model":       r.get("model"),
        "content_hash": r.get("content_hash"),
        "embedded_at": str(r.get("embedded_at")) if r.get("embedded_at") else None,
    }
    for k, v in (r.get("metadata") or {}).items():
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return {k: v for k, v in out.items() if v is not None}
```

---

## 14. Performance

| Workload | Numbers (PersistentClient on 4-vCPU / 16-GB / NVMe) |
|---|---|
| HNSW build (1 M) | ~8 min |
| Single ANN query | 2–6 ms p95 (in-process) |
| Single ANN query | 8–20 ms p95 (HTTP server) |
| QPS at recall 0.95 | 500 – 2 000 (single host) |
| `upsert` 200/batch | ~3 000 vectors/s |

Chroma 1.5 introduced **SPANN** for >100 M corpora (disk + RAM hot pages) — confirms a clear scaling story even for embedded.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (`collection.upsert`). |
| Bulk DELETE BY ID | Yes. |
| DELETE BY filter | Yes (Mongo-style `where`). |
| Metadata pre-filter in ANN | Yes. |
| Nested metadata | **No** — flatten. |
| Hybrid (sparse + dense) | **No native**, only `where_document` $contains. |
| Server-side embedding | Yes via embedding function (Lake4Rag uses BYO). |
| Multi-tenant | OK (DB → collection mapping). |
| Streaming sync throughput | Limited by single-process HNSW. |

---

## References

- Chroma docs — <https://docs.trychroma.com/>
- Update / upsert — <https://docs.trychroma.com/docs/collections/update-data>
- Cookbook — <https://cookbook.chromadb.dev/>
- HNSW config — <https://docs.trychroma.com/guides/hnsw>
- Chroma Cloud — <https://www.trychroma.com/cloud>
- GitHub releases — <https://github.com/chroma-core/chroma/releases>
