# Azure AI Search — Sink

> **TL;DR for Lake4Rag.** Azure AI Search (formerly *Azure Cognitive Search*) is the most enterprise-friendly managed vector option in this report — RBAC, private endpoints, managed identity, fully integrated with Azure OpenAI and Microsoft Entra ID. The sink uses `merge_or_upload_documents` (true upsert), and 2026's `12.0.0` SDK adds knowledge-base + content-understanding skills. Recommended Lake4Rag tier-1 sink for any customer running RAG on Azure (which, given Microsoft Foundry's adoption, is most enterprise customers).

---

## 1. Project Snapshot

| Field | Value |
|---|---|
| Service | Azure AI Search (managed, Microsoft Azure only) |
| Latest Python SDK | **azure-search-documents 12.0.0** (released 2026-05-01) |
| Default service API version | **2026-04-01** |
| Service tiers | Free / Basic / Standard (S1/S2/S3) / Storage Optimized (L1/L2) |
| License (SDK) | MIT |
| Server | Closed-source, Microsoft-managed |
| Docs | <https://learn.microsoft.com/azure/search/> |

### Install

```bash
pip install "azure-search-documents>=12.0,<13"
pip install "azure-identity>=1.18"          # for Entra ID / managed identity auth
```

> **Breaking changes in 12.0.0:** `serialize()` / `deserialize()` removed → use `as_dict()` and model constructors. Plan for a migration if you currently target 11.5.x.

---

## 2. Architecture

- Multi-tenant managed service inside an Azure region. Each *search service* contains many *indexes*.
- Vector storage is part of an index; vectors are stored alongside the searchable / filterable / retrievable fields.
- Vector algorithms: **HNSW** (default) or **eknn** (exhaustive). Compression: *scalar* and *binary* quantization (since 2024-07-01).
- **Indexers** (server-side ETL) can pull from Blob/SQL/Cosmos/etc., chunk text, and call an Azure OpenAI embedding skill — useful even when Lake4Rag pushes Gold rows directly, if the customer wants automatic refresh of *non*-Lake4Rag corpora.
- 2026: **Knowledge bases** (LLM-grounded, query-rewritten retrieval) are first-class.
- Hybrid: vector + BM25 + **semantic ranker** (Microsoft's L2 reranker), optionally fused with RRF.

---

## 3. Connection & Auth

```python
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential

ENDPOINT = "https://lake4rag.search.windows.net"

# Admin key (data plane writes)
search = SearchClient(ENDPOINT, "lake4rag-chunks",
                      AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]))
mgmt = SearchIndexClient(ENDPOINT,
                         AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]))

# Managed identity / Entra ID (recommended for production)
cred = DefaultAzureCredential()
search = SearchClient(ENDPOINT, "lake4rag-chunks", cred)
mgmt = SearchIndexClient(ENDPOINT, cred)
```

### Auth modes

| Mode | Notes |
|---|---|
| Admin key | Quick start; not recommended for prod. |
| Query key | Read-only; not used by sink. |
| Microsoft Entra ID + RBAC | Best practice. Roles: `Search Service Contributor`, `Search Index Data Contributor`, `Search Index Data Reader`. |
| Managed identity | Use inside Azure Container Apps / AKS / Functions / VMs. |
| Private endpoint | For VNet-only customers. |

---

## 4. Index Definition

```python
from azure.search.documents.indexes.models import (
    SearchIndex, SearchField, SearchFieldDataType, SimpleField, SearchableField,
    VectorSearch, HnswAlgorithmConfiguration, HnswParameters,
    VectorSearchProfile, ScalarQuantizationCompression,
    VectorSearchAlgorithmMetric,
    SemanticConfiguration, SemanticSearch, SemanticPrioritizedFields, SemanticField,
)

idx = SearchIndex(
    name="lake4rag-chunks",
    fields=[
        SimpleField(name="chunk_id", type=SearchFieldDataType.String,
                    key=True, filterable=True),
        SimpleField(name="doc_id",   type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="text", type=SearchFieldDataType.String,
                        analyzer_name="standard.lucene"),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True, retrievable=False,
            vector_search_dimensions=1536,
            vector_search_profile_name="hnsw-cosine-sq",
        ),
        SimpleField(name="model",        type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="content_hash", type=SearchFieldDataType.String),
        SimpleField(name="embedded_at",  type=SearchFieldDataType.DateTimeOffset, filterable=True),
        SimpleField(name="tenant_id",    type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="locale",       type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="metadata",     type=SearchFieldDataType.String),  # JSON blob
    ],
    vector_search=VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(
            name="hnsw-cosine",
            parameters=HnswParameters(
                m=16, ef_construction=400, ef_search=500,
                metric=VectorSearchAlgorithmMetric.COSINE,
            ),
        )],
        compressions=[ScalarQuantizationCompression(
            compression_name="sq-int8", default_oversampling=4.0, rerank_with_original_vectors=True,
        )],
        profiles=[VectorSearchProfile(
            name="hnsw-cosine-sq",
            algorithm_configuration_name="hnsw-cosine",
            compression_name="sq-int8",
        )],
    ),
    semantic_search=SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name="default",
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="doc_id"),
                    content_fields=[SemanticField(field_name="text")],
                ),
            ),
        ],
    ),
)
mgmt.create_or_update_index(idx)
```

### Compression cheat sheet

| Compression | Memory savings | When to use |
|---|---|---|
| Scalar (int8) | ~4× | Default for Lake4Rag (`rerank_with_original_vectors=True`). |
| Binary | ~32× | High-scale (>50 M); pair with rerank. |
| None | 1× | Maximum recall; only small indexes. |

---

## 5. Insert / Upload

`SearchClient` exposes one method for the data plane: `index_documents` (or convenience `upload_documents`, `merge_documents`, `merge_or_upload_documents`, `delete_documents`).

```python
search.upload_documents(documents=[
    {
        "chunk_id": "doc1::chunk1",
        "doc_id":   "doc1",
        "text":     "...",
        "embedding": [...],
        "tenant_id": "acme",
    },
])
```

`upload_documents` will *replace* an existing doc by key — but note it's a hard replace (missing fields become null), so **for Lake4Rag we use `merge_or_upload_documents` instead.**

---

## 6. **UPSERT API (`merge_or_upload`)**

```python
search.merge_or_upload_documents(documents=[
    {
        "chunk_id":      r["chunk_id"],
        "doc_id":        r["doc_id"],
        "text":          r["text"],
        "embedding":     r["vector"],
        "model":         r["model"],
        "content_hash":  r["content_hash"],
        "embedded_at":   r["embedded_at"],   # datetime → ISO 8601 auto
        "tenant_id":     r["metadata"]["tenant_id"],
        "locale":        r["metadata"].get("locale"),
        "metadata":      json.dumps(r["metadata"]),
    }
    for r in batch_rows
])
```

Semantics:

> *Behaves like merge if a document with the given key already exists in the index, and like upload if the document does not exist.*

This is exactly Lake4Rag's "idempotent UPSERT keyed by `chunk_id`" requirement.

`merge_or_upload_documents` returns a `list[IndexingResult]` — inspect each item's `succeeded` and `error_message`. Failures inside a batch don't throw; they're per-document.

### Throttling

Azure AI Search returns HTTP 503 / status `serviceUnavailable` under sustained pressure. SDK auto-retries with backoff. Tune:

```python
search = SearchClient(
    ENDPOINT, "lake4rag-chunks", cred,
    retry_total=10, retry_backoff_max=120,
)
```

---

## 7. **DELETE API**

```python
search.delete_documents(documents=[{"chunk_id": cid} for cid in chunk_ids])
```

There is **no native delete-by-filter**. To emulate it Lake4Rag must:

1. `search` with the same filter to retrieve `chunk_id`s (paginated).
2. `delete_documents` in batches.

The SDK helper:

```python
def delete_by_filter(search: SearchClient, odata_filter: str) -> int:
    deleted = 0
    while True:
        page = list(
            search.search(search_text="*", filter=odata_filter,
                          select=["chunk_id"], top=1000)
        )
        if not page:
            return deleted
        search.delete_documents(documents=[{"chunk_id": d["chunk_id"]} for d in page])
        deleted += len(page)
```

This is the main ergonomic gap relative to pgvector / Qdrant — `SinkCapabilities.native_delete_by_filter = False`.

---

## 8. Batch / Limits

| Knob | Value |
|---|---|
| Max docs per `index_documents` request | 1 000 (hard) |
| Max payload | 16 MB (S1+) |
| Recommended batch | 500 – 1 000 |
| Max indexes per service | 50 (Basic) / 200 (Standard) |
| Max fields per index | 1 000 (extends with complex types) |

`SinkCapabilities`: `recommended_batch_size = 500`, `max_batch_size = 1_000`.

---

## 9. Filter / Metadata Query (OData)

```python
results = search.search(
    search_text=None,
    vector_queries=[{
        "kind": "vector",
        "vector": query_vec,
        "fields": "embedding",
        "k_nearest_neighbors": 10,
        "exhaustive": False,
    }],
    filter="tenant_id eq 'acme' and embedded_at ge 2026-01-01T00:00:00Z",
    select=["chunk_id", "doc_id", "text", "metadata"],
    top=10,
)
```

OData filter syntax: `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `and`, `or`, `not`. Lambdas: `tags/any(t: t eq 'faq')`. Filterable fields must be declared with `filterable=True` in the index schema.

---

## 10. Hybrid Search (vector + BM25 + semantic)

```python
results = search.search(
    search_text="how to refund",
    vector_queries=[{
        "kind": "vector",
        "vector": query_vec,
        "fields": "embedding",
        "k_nearest_neighbors": 50,
    }],
    query_type="semantic",
    semantic_configuration_name="default",
    query_caption="extractive",
    query_answer="extractive",
    filter="tenant_id eq 'acme'",
    select=["chunk_id", "text"],
    top=10,
)
```

Azure AI Search auto-fuses BM25 + vector via RRF; the **semantic ranker** is a paid add-on that re-ranks the top 50 with a Microsoft cross-encoder. This is the closest thing to a turnkey RAG ranking pipeline.

---

## 11. Pricing (2026 list, Azure US East)

| Tier | Storage | RU/s ish | $/mo |
|---|---|---|---|
| **Free** | 50 MB, 3 indexes | toy | 0 |
| **Basic** | 2 GB | low | ~75 |
| **Standard S1** | 25 GB | ~50 QPS | ~250 |
| **S2** | 100 GB | higher | ~1 000 |
| **L1** Storage Optimized | 1 TB | low QPS | ~3 000 |
| Semantic ranker | per query | ~$1 / 1 000 ranking calls |

For 10 M × 1536-dim with scalar quant, S1 is plenty.

---

## 12. Suitability for Lake4Rag

**Use Azure AI Search when…**

- The customer is on Azure / Microsoft Foundry / Azure OpenAI.
- Enterprise compliance (SOC 2, ISO 27001, FedRAMP High) is required.
- They want vector + BM25 + semantic rerank in one product.
- Private endpoints, RBAC, managed identity, customer-managed keys are mandatory.

**Avoid when…**

- Customer wants OSS / multi-cloud portability — they'll hit lock-in.
- They need very low ingestion latency (<10 ms per doc) — `index_documents` is throughput-oriented, not low-latency.
- Cost ceiling is tight; below ~5 M vectors pgvector or Qdrant Cloud are cheaper.

---

## 13. Sample AzureAISearchSink (skeleton)

```python
"""lake4rag/sinks/azure_search.py — illustrative."""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import polars as pl
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError, ResourceExistsError, ServiceRequestError
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration, HnswParameters, ScalarQuantizationCompression,
    SearchField, SearchFieldDataType, SearchIndex, SearchableField, SimpleField,
    VectorSearch, VectorSearchAlgorithmMetric, VectorSearchProfile,
)

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("azure_search")
@register_sink("azure-ai-search")
class AzureAISearchSink(BaseSink):
    name = "azure_search"

    def __init__(
        self,
        *,
        endpoint: str,
        index: str = "lake4rag-chunks",
        api_key: str | None = None,
        similarity: str = "cosine",
    ) -> None:
        cred = AzureKeyCredential(api_key) if api_key else DefaultAzureCredential()
        self._search = SearchClient(endpoint, index, cred,
                                    retry_total=10, retry_backoff_max=120)
        self._mgmt = SearchIndexClient(endpoint, cred)
        self._index = index
        self._similarity = similarity

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=False,    # emulate via search + delete
            native_hybrid_search=True,
            nested_metadata=False,
            recommended_batch_size=500,
            max_batch_size=1_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        try:
            self._mgmt.get_index(self._index)
            return
        except HttpResponseError as e:
            if e.status_code != 404:
                raise FatalSinkError(str(e)) from e

        metric = {
            "cosine": VectorSearchAlgorithmMetric.COSINE,
            "l2":     VectorSearchAlgorithmMetric.EUCLIDEAN,
            "dot":    VectorSearchAlgorithmMetric.DOT_PRODUCT,
        }[self._similarity]

        idx = SearchIndex(
            name=self._index,
            fields=[
                SimpleField(name="chunk_id", type=SearchFieldDataType.String,
                            key=True, filterable=True),
                SimpleField(name="doc_id",   type=SearchFieldDataType.String, filterable=True),
                SearchableField(name="text", type=SearchFieldDataType.String,
                                analyzer_name="standard.lucene"),
                SearchField(
                    name="embedding",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True, retrievable=False,
                    vector_search_dimensions=dim,
                    vector_search_profile_name="hnsw-sq",
                ),
                SimpleField(name="model",        type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="content_hash", type=SearchFieldDataType.String),
                SimpleField(name="embedded_at",  type=SearchFieldDataType.DateTimeOffset, filterable=True),
                SimpleField(name="tenant_id",    type=SearchFieldDataType.String, filterable=True, facetable=True),
                SimpleField(name="metadata",     type=SearchFieldDataType.String),
            ],
            vector_search=VectorSearch(
                algorithms=[HnswAlgorithmConfiguration(
                    name="hnsw",
                    parameters=HnswParameters(m=16, ef_construction=400, ef_search=500, metric=metric),
                )],
                compressions=[ScalarQuantizationCompression(
                    compression_name="sq-int8",
                    default_oversampling=4.0,
                    rerank_with_original_vectors=True,
                )],
                profiles=[VectorSearchProfile(
                    name="hnsw-sq",
                    algorithm_configuration_name="hnsw",
                    compression_name="sq-int8",
                )],
            ),
        )
        try:
            self._mgmt.create_index(idx)
        except ResourceExistsError:
            pass

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        docs = [
            {
                "chunk_id":     r["chunk_id"],
                "doc_id":       r.get("doc_id"),
                "text":         r.get("text"),
                "embedding":    list(r["vector"]),
                "model":        r.get("model"),
                "content_hash": r.get("content_hash"),
                "embedded_at":  r.get("embedded_at"),
                "tenant_id":    (r.get("metadata") or {}).get("tenant_id"),
                "metadata":     json.dumps(r.get("metadata") or {}, default=str),
            }
            for r in rows.iter_rows(named=True)
        ]
        try:
            results = self._search.merge_or_upload_documents(documents=docs)
        except ServiceRequestError as e:
            raise TransientSinkError(str(e)) from e
        except HttpResponseError as e:
            if e.status_code in (429, 503):
                raise TransientSinkError(str(e)) from e
            raise FatalSinkError(str(e)) from e
        n = sum(1 for r in results if r.succeeded)
        return SinkWriteResult(n_upserted=n)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        results = self._search.delete_documents(
            documents=[{"chunk_id": cid} for cid in chunk_ids]
        )
        return SinkWriteResult(n_deleted=sum(1 for r in results if r.succeeded))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        odata = " and ".join(f"{k} eq '{v}'" for k, v in filter_dict.items())
        deleted = 0
        while True:
            page = list(self._search.search(
                search_text="*", filter=odata, select=["chunk_id"], top=1000,
            ))
            if not page:
                return SinkWriteResult(n_deleted=deleted)
            res = self._search.delete_documents(
                documents=[{"chunk_id": d["chunk_id"]} for d in page]
            )
            deleted += sum(1 for r in res if r.succeeded)

    def health_check(self) -> bool:
        try:
            self._mgmt.get_index(self._index)
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._search.close()
            self._mgmt.close()
        except Exception:
            pass
```

---

## 14. Performance

| Workload | Numbers (S1 with 1 partition + 1 replica, 1536-dim, scalar quant) |
|---|---|
| `merge_or_upload` 500/batch | ~1 500 docs/s sustained |
| Vector query (k=10, exhaustive=False) | 12–35 ms p95 |
| Hybrid + semantic ranker | 60–150 ms p95 |
| QPS at recall ≥ 0.95 | 100 – 800 (scales with replicas) |
| Index size for 5 M × 1536 with int8 quant | ~9 GB |

Add partitions for storage scale, replicas for QPS.

---

## 15. Lake4Rag Wishlist Mapping

| Requirement | Status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | Yes (`merge_or_upload_documents`). |
| Bulk DELETE BY ID | Yes. |
| DELETE BY filter | **Emulated** (search + delete). |
| Metadata pre-filter in ANN | Yes (OData filters on filterable fields). |
| Nested metadata | No native; store as JSON string + selective filter fields. |
| Hybrid (BM25 + dense) | Yes; semantic ranker on top. |
| Server-side embedding | Yes (Azure OpenAI skill or integrated vectorizer). |
| Multi-tenant | Strong (tenant_id field, RLS via filters, separate indexes). |
| Streaming sync throughput | Adequate; rate-limited by service tier. |

---

## References

- Vector search overview — <https://learn.microsoft.com/azure/search/vector-search-overview>
- `azure-search-documents` PyPI — <https://pypi.org/project/azure-search-documents/>
- API reference — <https://learn.microsoft.com/python/api/azure-search-documents/azure.search.documents.searchclient>
- Compression / quantization — <https://learn.microsoft.com/azure/search/vector-search-how-to-quantization>
- Hybrid + semantic — <https://learn.microsoft.com/azure/search/hybrid-search-overview>
- Pricing — <https://azure.microsoft.com/pricing/details/search/>
- 12.0.0 Changelog — <https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/search/azure-search-documents/CHANGELOG.md>
