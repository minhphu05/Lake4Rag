# Elasticsearch (`dense_vector`) — Sink

> **TL;DR for Lake4Rag.** Elasticsearch turns the world's most-deployed search engine into a vector store. The 9.x line ships proper HNSW under `dense_vector`, server-side **BBQ (Better Binary Quantization)**, and **RRF / `retriever`** for hybrid (BM25 + ANN) in a single query DSL. UPSERT is via the `_bulk` API with `update + doc_as_upsert`. Recommended Lake4Rag tier-2 sink for any customer already running Elastic for logs, observability, or full-text — they get vector search "for free".

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Latest server | **Elasticsearch 9.3.x** (2026-Q1; 9.3.0 released 2026-02-03) |
| Latest Python client | **elasticsearch-py 9.3.x** |
| License | **Elastic License v2 (ELv2) + SSPL** (server). Apache 2.0 client. |
| Repo | <https://github.com/elastic/elasticsearch> |
| Python repo | <https://github.com/elastic/elasticsearch-py> |
| Docs | <https://www.elastic.co/guide/en/elasticsearch/reference/current/> |
| Cloud | Elastic Cloud (Elastic Stack, ESS) |
| Distros | Elastic Stack (proprietary), OpenSearch (Apache 2.0 fork) |

> **License note for Lake4Rag.** ELv2 disallows offering ES as a managed service to third parties; for customer deployments it is fine. If a customer needs a fully OSS path, point them at OpenSearch — the Sink can target both with the same client (`opensearch-py` is API-compatible-ish).

### Install

```bash
pip install "elasticsearch[async]>=9.3,<10"

# Server via Docker
docker run -d --name es \
  -e discovery.type=single-node \
  -e xpack.security.enabled=false \
  -e ES_JAVA_OPTS="-Xms2g -Xmx2g" \
  -p 9200:9200 \
  docker.elastic.co/elasticsearch/elasticsearch:9.3.0
```

---

## 2. Architecture

- Distributed cluster of `master` / `data` / `ingest` / `coordinating` nodes.
- Indexes are sharded; vectors live on data nodes alongside Lucene segments.
- ANN: HNSW (default), with optional BBQ quantization since 8.16, 8-bit & 4-bit since 8.x.
- Search DSL combines `match`/`match_phrase` (BM25) with `knn` clauses; the new `retriever` block (8.16+) makes hybrid declarative.
- Hot/warm/cold/frozen tiers — vector indexes can roll into searchable snapshots.
- Bulk write throughput is excellent (`_bulk` plus the `helpers.bulk` Python helper).

---

## 3. Connection & Auth

```python
from elasticsearch import Elasticsearch, AsyncElasticsearch

es = Elasticsearch(
    "https://es.example.com:9200",
    api_key=os.environ["ES_API_KEY"],
    ca_certs="/etc/ssl/elastic.crt",
    request_timeout=60,
)

# Async
es = AsyncElasticsearch(
    cloud_id=os.environ["ES_CLOUD_ID"],
    api_key=os.environ["ES_API_KEY"],
)
```

### Auth modes

| Mode | Notes |
|---|---|
| `api_key=...` | Recommended for service accounts. |
| `basic_auth=("elastic", "pwd")` | Default elastic user. |
| `bearer_auth=...` | Token-based / OIDC. |
| Cloud ID + API key | Easiest for Elastic Cloud. |
| mTLS | Enterprise. |

---

## 4. Index Mapping

```python
mapping = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 1,
        "index.knn": True,
    },
    "mappings": {
        "properties": {
            "chunk_id":     {"type": "keyword"},
            "doc_id":       {"type": "keyword"},
            "text":         {"type": "text"},
            "embedding": {
                "type": "dense_vector",
                "dims": 1536,
                "index": True,
                "similarity": "cosine",          # cosine | dot_product | l2_norm | max_inner_product
                "index_options": {
                    "type": "bbq_hnsw",          # bbq_hnsw | int8_hnsw | int4_hnsw | hnsw | flat
                    "m": 16,
                    "ef_construction": 128,
                    "on_disk_rescore": True,     # 9.3 new
                },
            },
            "model":        {"type": "keyword"},
            "content_hash": {"type": "keyword"},
            "embedded_at":  {"type": "date"},
            "metadata":     {"type": "flattened"},
        }
    },
}

es.indices.create(index="lake4rag-chunks", body=mapping, ignore=400)
```

> **Choose `bbq_hnsw` by default** for 1536-dim embeddings — saves ~32× RAM with minimal recall loss after re-rank. Keep raw `embedding` on disk via `on_disk_rescore=True` for the rerank pass.

---

## 5. Insert API

`_bulk` with `index` action — appends, no upsert semantics:

```python
from elasticsearch import helpers

actions = [
    {
        "_index": "lake4rag-chunks",
        "_id":    r["chunk_id"],
        "_source": {
            "chunk_id":   r["chunk_id"],
            "doc_id":     r["doc_id"],
            "text":       r["text"],
            "embedding":  r["vector"],
            "model":      r["model"],
            "content_hash": r["content_hash"],
            "embedded_at": r["embedded_at"].isoformat(),
            "metadata":   r["metadata"],
        },
    }
    for r in batch_rows
]
ok, errors = helpers.bulk(es, actions, raise_on_error=False)
```

---

## 6. **UPSERT API** (the Lake4Rag default)

```python
actions = [
    {
        "_op_type": "update",
        "_index":   "lake4rag-chunks",
        "_id":      r["chunk_id"],
        "doc": {
            "chunk_id":  r["chunk_id"],
            "doc_id":    r["doc_id"],
            "text":      r["text"],
            "embedding": r["vector"],
            "model":     r["model"],
            "embedded_at": r["embedded_at"].isoformat(),
            "metadata":  r["metadata"],
        },
        "doc_as_upsert": True,
    }
    for r in batch_rows
]
ok, errors = helpers.bulk(es, actions, raise_on_error=False, max_retries=3)
```

`doc_as_upsert=True` is the canonical pattern: insert if absent, full overwrite if present. For partial updates (e.g. only metadata changed) keep just the changed fields in `doc`.

### `pack_dense_vector` (9.3 new)

```python
from elasticsearch.helpers import pack_dense_vector

actions = [
    {
        "_op_type": "update", "_index": "lake4rag-chunks", "_id": r["chunk_id"],
        "doc": {
            "embedding": pack_dense_vector(r["vector"]),   # ~30% smaller payload
            "doc_id": r["doc_id"], "text": r["text"],
        },
        "doc_as_upsert": True,
    }
    for r in batch_rows
]
```

`pack_dense_vector` compresses floats on the wire — recommended for any sink that pushes large batches.

---

## 7. **DELETE API**

```python
actions = [
    {"_op_type": "delete", "_index": "lake4rag-chunks", "_id": cid}
    for cid in chunk_ids
]
helpers.bulk(es, actions, raise_on_error=False)

es.delete_by_query(
    index="lake4rag-chunks",
    body={"query": {"term": {"metadata.tenant_id": "acme"}}},
    refresh=True,
    conflicts="proceed",
)
```

`delete_by_query` is asynchronous on the server — pass `wait_for_completion=False` to return a task ID for very large deletes, then poll `tasks.get(task_id)`.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Recommended `_bulk` batch | 5 – 15 MB compressed (~1 000 – 5 000 docs at 1536-dim with BBQ) |
| Max single document | 100 MB hard, but stay <10 MB |
| Bulk timeout | Default 30 s; increase for very large batches |
| Refresh interval | Set `refresh_interval: -1` during bulk ingest, then `1s` for serving |
| `streaming_bulk` flush | New `flush_after_seconds` knob in 9.2+ |

`SinkCapabilities`: `recommended_batch_size = 1_000`, `max_batch_size = 10_000`.

---

## 9. Filter / Metadata Query

```python
res = es.search(
    index="lake4rag-chunks",
    knn={
        "field": "embedding",
        "query_vector": query_vec,
        "k": 10,
        "num_candidates": 200,
        "filter": [
            {"term": {"metadata.tenant_id": "acme"}},
            {"terms": {"metadata.locale": ["en", "fr"]}},
            {"range": {"embedded_at": {"gte": "2026-01-01"}}},
        ],
    },
    _source=["chunk_id", "text", "metadata"],
)
```

`metadata` mapped as `flattened` allows arbitrary keys with consistent filterability.

---

## 10. Hybrid Search (BM25 + dense, native)

Elasticsearch 8.16+ has a `retriever` block with built-in **RRF**:

```python
res = es.search(
    index="lake4rag-chunks",
    retriever={
        "rrf": {
            "retrievers": [
                {
                    "standard": {
                        "query": {"match": {"text": "how to refund"}},
                    }
                },
                {
                    "knn": {
                        "field": "embedding",
                        "query_vector": query_vec,
                        "k": 50, "num_candidates": 200,
                    }
                },
            ],
            "rank_window_size": 50,
            "rank_constant": 60,
        }
    },
    size=10,
)
```

Add `text_similarity_reranker` retrievers (8.18+) to layer Cohere / Voyage rerankers on top.

---

## 11. Pricing / Hardware

### Self-hosted

- 16 vCPU / 64 GB RAM / 500 GB NVMe holds ~50 M × 1536-dim with BBQ.
- BBQ + on-disk rescore: working set in RAM is ~`vectors × dim / 32` bytes.
- Use 1 primary + 1 replica per shard for HA.

### Elastic Cloud

- **Hot tier** ~$0.16 / GB-hour for Search-Optimized profile.
- **Standard:** $95/mo for 8 GB RAM data tier.
- Frozen tier: tens of cents per GB-month for archived corpora.

---

## 12. Suitability for Lake4Rag

**Use ES when…**

- The customer already runs Elastic for logs / search.
- They need rich BM25 (analyzers, synonyms, language-specific) plus dense ANN in one query.
- Massive scale and cold-tier archival are part of the requirement.
- They want production-grade observability, security, and RBAC out of the box.

**Avoid when…**

- Light dev experience — ES is heavier than pgvector / Chroma to operate.
- License-sensitive ("must be Apache 2.0") — point at OpenSearch instead.

---

## 13. Sample ElasticsearchSink (skeleton)

```python
"""lake4rag/sinks/elasticsearch.py — illustrative."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import (
    ConflictError, ConnectionError, ConnectionTimeout, TransportError,
)

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("elasticsearch")
@register_sink("opensearch")
class ElasticsearchSink(BaseSink):
    name = "elasticsearch"

    def __init__(
        self,
        *,
        hosts: list[str] | str,
        api_key: str | None = None,
        index: str = "lake4rag-chunks",
        similarity: str = "cosine",
        index_options_type: str = "bbq_hnsw",
        on_disk_rescore: bool = True,
    ) -> None:
        self._es = Elasticsearch(hosts, api_key=api_key, request_timeout=60)
        self._index = index
        self._similarity = similarity
        self._index_options_type = index_options_type
        self._on_disk_rescore = on_disk_rescore

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            native_hybrid_search=True,
            nested_metadata=True,
            recommended_batch_size=1_000,
            max_batch_size=10_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        if self._es.indices.exists(index=self._index):
            return
        self._es.indices.create(
            index=self._index,
            body={
                "settings": {"number_of_shards": 1, "number_of_replicas": 1},
                "mappings": {
                    "properties": {
                        "chunk_id":   {"type": "keyword"},
                        "doc_id":     {"type": "keyword"},
                        "text":       {"type": "text"},
                        "embedding": {
                            "type": "dense_vector", "dims": dim, "index": True,
                            "similarity": self._similarity,
                            "index_options": {
                                "type": self._index_options_type,
                                "m": 16, "ef_construction": 128,
                                "on_disk_rescore": self._on_disk_rescore,
                            },
                        },
                        "model":        {"type": "keyword"},
                        "content_hash": {"type": "keyword"},
                        "embedded_at":  {"type": "date"},
                        "metadata":     {"type": "flattened"},
                    }
                },
            },
        )

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        actions = [
            {
                "_op_type": "update",
                "_index":   self._index,
                "_id":      r["chunk_id"],
                "doc": {
                    "chunk_id":  r["chunk_id"],
                    "doc_id":    r.get("doc_id"),
                    "text":      r.get("text"),
                    "embedding": list(r["vector"]),
                    "model":     r.get("model"),
                    "content_hash": r.get("content_hash"),
                    "embedded_at": r["embedded_at"].isoformat()
                        if r.get("embedded_at") else None,
                    "metadata":  r.get("metadata") or {},
                },
                "doc_as_upsert": True,
            }
            for r in rows.iter_rows(named=True)
        ]
        try:
            ok, errors = helpers.bulk(
                self._es, actions, raise_on_error=False, max_retries=3,
            )
        except (ConnectionError, ConnectionTimeout) as e:
            raise TransientSinkError(str(e)) from e
        except TransportError as e:
            if e.status_code in (429, 503):
                raise TransientSinkError(str(e)) from e
            raise FatalSinkError(str(e)) from e
        return SinkWriteResult(n_upserted=ok)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        actions = [
            {"_op_type": "delete", "_index": self._index, "_id": cid}
            for cid in chunk_ids
        ]
        ok, _ = helpers.bulk(self._es, actions, raise_on_error=False)
        return SinkWriteResult(n_deleted=ok)

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        must = [{"term": {f"metadata.{k}": v}} for k, v in filter_dict.items()]
        res = self._es.delete_by_query(
            index=self._index,
            body={"query": {"bool": {"must": must}}},
            refresh=True, conflicts="proceed",
        )
        return SinkWriteResult(n_deleted=int(res.get("deleted", 0)))

    def health_check(self) -> bool:
        try:
            return self._es.cluster.health()["status"] in ("green", "yellow")
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._es.close()
        except Exception:
            pass
```

---

## 14. Performance

| Workload | Numbers (3-node cluster, 16 vCPU / 64 GB each, BBQ HNSW, 1536-dim) |
|---|---|
| Bulk indexing | ~30 k vectors/s sustained |
| `knn` query (k=10, 200 candidates) | 6–15 ms p95 |
| QPS at recall 0.95 | 3 000 – 8 000 |
| Hybrid (BM25 + kNN + RRF) | 12–25 ms p95 |
| BBQ recall vs raw | typically -1 to -3 percentage points after rerank |

ES's own ann-benchmarks fork is the canonical source ([elastic/vector-search-benchmark](https://github.com/elastic/vector-search-benchmark)).

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (`doc_as_upsert`). |
| Bulk DELETE BY ID | Yes (`_bulk` delete). |
| DELETE BY filter | Yes (`delete_by_query`). |
| Metadata pre-filter in ANN | Yes. |
| Nested metadata | Yes (`flattened` or `nested` types). |
| Hybrid (BM25 + dense) | Yes — `retriever` + RRF. |
| Server-side embedding | Yes (Inference API + ELSER, e5, etc.). |
| Multi-tenant | Strong (index per tenant or alias + filter). |
| Streaming sync throughput | Excellent (bulk API). |

---

## References

- Dense vector field type — <https://www.elastic.co/guide/en/elasticsearch/reference/current/dense-vector.html>
- kNN search — <https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html>
- BBQ quantization — <https://www.elastic.co/search-labs/blog/elasticsearch-bbq-vector-search>
- Retrievers (RRF / hybrid) — <https://www.elastic.co/guide/en/elasticsearch/reference/current/retrievers-overview.html>
- Python client release notes — <https://www.elastic.co/guide/en/elasticsearch/client/python-api/current/release-notes.html>
- Bulk API helpers — <https://www.elastic.co/guide/en/elasticsearch/client/python-api/current/helpers.html>
- Elasticsearch 9.3 release — <https://github.com/elastic/elasticsearch-py/releases/tag/v9.3.0>
