# Guide: writing a custom sink

This guide builds a complete custom sink end-to-end. We use [Weaviate](https://weaviate.io/) as the running example, but the same shape applies to Vespa, Chroma, OpenSearch, Elasticsearch, ScyllaDB, or anything else that can store `(id, vector, payload)` triples.

## 1. The contract (recap)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
import polars as pl

@dataclass
class SinkWriteResult:
    n_upserted: int = 0
    n_deleted: int = 0

class BaseSink(ABC):
    name: str = "base"

    @abstractmethod
    def ensure_schema(self, *, dim: int) -> None: ...

    @abstractmethod
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult: ...

    @abstractmethod
    def delete(self, chunk_ids: list[str]) -> SinkWriteResult: ...

    # Optional
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame: ...
    def close(self) -> None: ...
```

Lake4Rag will only ever call `ensure_schema`, `upsert`, `delete`, and (if you implemented it) `search`.

## 2. Why so few methods?

Because Lake4Rag's pipeline gives you the diff. The Syncer reads Gold's Change Data Feed and hands you exactly:

- A DataFrame of rows to upsert (`insert` and `update_postimage` events).
- A list of chunk_ids to delete.

You don't need to detect changes, reconcile state, or chunk anything. Just write the bytes the framework hands you.

## 3. A complete WeaviateSink

```python
# my_project/sinks/weaviate_sink.py
from __future__ import annotations
import json
import polars as pl
from lake4rag.sinks.base import BaseSink, SinkWriteResult


class WeaviateSink(BaseSink):
    """Push Gold rows into a Weaviate class."""

    name = "weaviate"

    def __init__(
        self,
        *,
        url: str,
        api_key: str | None = None,
        class_name: str = "Lake4RagChunk",
    ):
        try:
            import weaviate                  # pip install weaviate-client
        except ImportError as e:
            raise ImportError(
                "WeaviateSink requires `weaviate-client`. "
                "Install with: pip install weaviate-client"
            ) from e

        self._client = weaviate.connect_to_custom(
            http_host=url,
            http_port=443,
            http_secure=True,
            grpc_host=url,
            grpc_port=50051,
            grpc_secure=True,
            auth_credentials=weaviate.AuthApiKey(api_key) if api_key else None,
        )
        self._class = class_name
        self._dim: int | None = None

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        from weaviate.classes.config import Configure, DataType, Property

        self._dim = dim
        if self._client.collections.exists(self._class):
            return
        self._client.collections.create(
            name=self._class,
            properties=[
                Property(name="chunk_id",     data_type=DataType.TEXT),
                Property(name="doc_id",       data_type=DataType.TEXT),
                Property(name="text",         data_type=DataType.TEXT),
                Property(name="model",        data_type=DataType.TEXT),
                Property(name="content_hash", data_type=DataType.TEXT),
                Property(name="metadata",     data_type=DataType.OBJECT),
            ],
            vectorizer_config=Configure.Vectorizer.none(),  # we supply vectors
        )

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        if self._dim is None:
            self.ensure_schema(dim=len(rows["embedding"][0]))

        coll = self._client.collections.get(self._class)
        with coll.batch.dynamic() as batch:
            for r in rows.iter_rows(named=True):
                meta = json.loads(r.get("metadata") or "{}")
                batch.add_object(
                    properties={
                        "chunk_id":     r["chunk_id"],
                        "doc_id":       r["doc_id"],
                        "text":         r["text"],
                        "model":        r.get("model"),
                        "content_hash": r.get("content_hash"),
                        "metadata":     meta,
                    },
                    uuid=_chunk_id_to_uuid(r["chunk_id"]),
                    vector=list(r["embedding"]),
                )
        return SinkWriteResult(n_upserted=rows.height)

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: list[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        coll = self._client.collections.get(self._class)
        n = 0
        for cid in chunk_ids:
            coll.data.delete_by_id(_chunk_id_to_uuid(cid))
            n += 1
        return SinkWriteResult(n_deleted=n)

    def close(self) -> None:
        self._client.close()


def _chunk_id_to_uuid(chunk_id: str) -> str:
    import hashlib, uuid
    namespace = uuid.UUID(int=int(hashlib.sha1(b"lake4rag").hexdigest()[:32], 16))
    return str(uuid.uuid5(namespace, chunk_id))
```

## 4. Wire it into a pipeline

```python
from my_project.sinks.weaviate_sink import WeaviateSink

pipeline.with_sink(
    WeaviateSink(url="my-cluster.weaviate.network", api_key=os.environ["WEAVIATE_API_KEY"])
)
pipeline.run_incremental_sync(source="...")
```

That's it. The Syncer will call `ensure_schema` on first contact, `upsert` for new / changed Gold rows, and `delete` for chunks that disappeared from Gold.

## 5. Testing

```python
# tests/test_weaviate_sink.py
import polars as pl
from datetime import datetime, timezone
from unittest.mock import MagicMock
from my_project.sinks.weaviate_sink import WeaviateSink
from lake4rag.utils.schemas import GOLD_SCHEMA


def test_weaviate_sink_upsert_calls_batch(monkeypatch):
    sink = WeaviateSink.__new__(WeaviateSink)   # bypass __init__ (no real client)
    sink._client = MagicMock()
    sink._class = "T"
    sink._dim = 4

    rows = pl.DataFrame(
        [
            dict(
                chunk_id="a", doc_id="d", text="t", embedding=[0.1, 0.2, 0.3, 0.4],
                embedding_dim=4, model="m", content_hash="h",
                embedded_at=datetime.now(tz=timezone.utc), metadata="{}",
            )
        ],
        schema=GOLD_SCHEMA,
    )
    res = sink.upsert(rows)
    assert res.n_upserted == 1
```

For an integration test, spin up Weaviate with `docker compose` and add `@pytest.mark.integration`.

## 6. Don't reinvent retries

Lake4Rag does **not** wrap your sink in `tenacity`. We don't know which exceptions are transient for your provider.

Either:

- Configure the underlying SDK's retry policy (most modern SDKs have one), or
- Wrap your `upsert` / `delete` body in `tenacity` yourself.

Be careful to make the operation idempotent (which `upsert` keyed by `chunk_id` already is).

## 7. Multi-tenancy / namespacing

If your sink supports namespaces (Pinecone, Qdrant, Weaviate multi-tenancy, ...), expose it as a constructor arg and store it as instance state. The Syncer doesn't care.

```python
WeaviateSink(url=..., api_key=..., class_name="TenantA_Chunks")
```

For per-tenant pipelines, just instantiate one Lake4Rag pipeline per tenant -- they will all share the underlying Delta Lake.

## 8. Sharing your sink

Like custom parsers, custom sinks can ship as separate packages (e.g. `lake4rag-weaviate`). When yours is ready, send a PR to the main README to add it to the "Supported sinks" table.
