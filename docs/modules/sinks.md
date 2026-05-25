# Sinks module

A Sink is the bridge between Lake4Rag's Gold table and an external vector database. Lake4Rag's pipeline reads Gold's Change Data Feed and calls only two methods on each registered sink:

- `upsert(rows: pl.DataFrame) -> SinkWriteResult`
- `delete(chunk_ids: list[str]) -> SinkWriteResult`

That narrow contract is why migrating between vector databases is a config change, not a refactor.

## The Source-of-Truth principle

```
Gold (Delta) ────► Sink A (pgvector)
              ────► Sink B (MongoDB)
              ────► Sink C (Qdrant)
              ────► ...
```

Sinks are **materialised views** of Gold. If you lose your Qdrant cluster, you re-create it and let Lake4Rag re-sync from Gold. No re-embedding required, no original-data scramble.

You can also subscribe **multiple** sinks to the same Gold. Each one keeps its own checkpoint under `<storage_uri>/_checkpoints/sink_<name>.json`, so if one sink lags it does not block the others.

## Built-in sinks

| Class | Best for | Extra |
|---|---|---|
| `InMemorySink` | Tests, demos, notebooks. | (built-in) |
| `PgVectorSink` | ACID-strict relational stack, joins between vectors and business tables, mature ops story. | `pip install lake4rag[pgvector]` |
| `MongoVectorSink` | Document-shaped corpora with rich JSON metadata + Atlas Vector Search. | `pip install lake4rag[mongodb]` |
| `QdrantSink` | Self-hosted, payload filtering, generous free tier. | `pip install lake4rag[qdrant]` |
| `MilvusSink` | Huge corpora, GPU-accelerated indexes, on-prem. | `pip install lake4rag[milvus]` |
| `PineconeSink` | Managed SaaS, zero ops. | `pip install lake4rag[pinecone]` |

## Choosing a sink

There is no single "best" vector database. The right answer depends on your existing infrastructure, your operations team, your latency / throughput / cost targets, and your filtering needs.

### `PgVectorSink` (PostgreSQL + pgvector)

**Pick when:** your team already runs Postgres, you want ACID semantics, you need to join vector search with business tables (orders, users, permissions), or you simply trust your DBAs more than any new database vendor.

```python
from lake4rag.sinks import PgVectorSink

sink = PgVectorSink(
    connection_string="postgresql://user:pwd@host:5432/dbname",
    table="lake4rag_chunks",
    distance="cosine",     # or "l2", "inner"
    index_lists=100,       # ivfflat
)
```

`ensure_schema(dim=...)` creates the table, the `pgvector` extension, and the ANN index automatically.

### `MongoVectorSink` (MongoDB Atlas Vector Search)

**Pick when:** your corpus is naturally document-shaped (each chunk has rich JSON metadata), you already pay Atlas, or you want to combine vector search with Mongo's expressive `$match` filters.

```python
from lake4rag.sinks import MongoVectorSink

sink = MongoVectorSink(
    connection_string="mongodb+srv://...",
    database="rag",
    collection="legal_docs",
    index_name="vector_index",   # Atlas creates the actual ANN index
)
```

> Atlas Vector Search indexes must be created with the Atlas API or UI -- Lake4Rag does not have permission to do that for you. Make sure the index `vector_index` exists, with `embedding` as the vector path, and dimensions matching your embedder.

### `QdrantSink`

**Pick when:** you want a generous free tier, fast self-hosting, or rich payload filtering.

```python
from lake4rag.sinks import QdrantSink

sink = QdrantSink(
    url="http://localhost:6333",
    api_key=None,                 # set for Qdrant Cloud
    collection="lake4rag_chunks",
    distance="Cosine",            # or "Dot", "Euclid"
)
```

### `MilvusSink`

**Pick when:** you have a huge corpus (10M+ chunks), need GPU-accelerated indexes, or already run Milvus on-prem.

```python
from lake4rag.sinks import MilvusSink

sink = MilvusSink(
    uri="http://localhost:19530",
    token=None,
    collection="lake4rag_chunks",
    metric_type="COSINE",
    index_type="IVF_FLAT",        # or "HNSW", "AUTOINDEX"
)
```

### `PineconeSink`

**Pick when:** you want managed SaaS with zero infrastructure overhead.

```python
from lake4rag.sinks import PineconeSink

sink = PineconeSink(
    index_name="lake4rag-chunks",
    cloud="aws",
    region="us-east-1",
    metric="cosine",
)
```

Set `PINECONE_API_KEY` in your environment.

### `InMemorySink`

**Pick when:** you're writing tests, demoing in a notebook, or want a smoke check before wiring up a real sink.

```python
from lake4rag.sinks import InMemorySink
sink = InMemorySink()
pipeline.with_sink(sink)
# ...
sink.search(query_embedding, k=5)
```

## Writing a custom sink

See [Custom sink guide](../guides/custom-sink.md) for the full walkthrough. Short version:

```python
from lake4rag.sinks.base import BaseSink, SinkWriteResult
import polars as pl

class WeaviateSink(BaseSink):
    name = "weaviate"

    def __init__(self, url: str, api_key: str): ...

    def ensure_schema(self, *, dim: int) -> None: ...

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        # idempotent upsert keyed by `chunk_id`
        ...

    def delete(self, chunk_ids: list[str]) -> SinkWriteResult: ...
```

Implement those four methods (plus the optional `search` and `close`) and you have a fully featured Lake4Rag sink.
