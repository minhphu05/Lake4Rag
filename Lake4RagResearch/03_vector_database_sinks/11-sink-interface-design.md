# `BaseSink` ABC Design for Lake4Rag

> The Sink layer is Lake4Rag's bridge between the Gold Delta table (Source of
> Truth) and a target Vector DB. This document specifies the abstract base class,
> the DataFrame schema contract, error handling, retry/batching policy, and a
> step-by-step recipe for adding a custom Sink.

---

## 1. Goals

1. **Cheapest possible per-backend code.** Sinks should expose four methods:
   `ensure_schema`, `upsert`, `delete`, `close`. Anything else is opt-in.
2. **No leaky abstractions.** A Sink author should never need to know about
   Polars internals, Delta CDF, or the pipeline scheduler — only how to talk
   to their backend.
3. **Capability-driven planning.** Sinks declare what they can do natively;
   the framework does the rest (e.g. emulating delete-by-filter via select +
   delete) so backend code stays focused.
4. **Idempotent UPSERT/DELETE keyed by `chunk_id`.** Lake4Rag may replay CDF
   batches (after crash, after manual re-sync); a Sink that observes the same
   row twice must not produce duplicates or partial state.
5. **At-least-once with bounded retries.** Transient failures retry with
   exponential backoff; fatal failures bubble up immediately.
6. **Pluggable.** Users register their own sinks via a decorator; we never
   need to fork the framework.

---

## 2. The DataFrame Schema Contract

Every Sink receives a Polars `DataFrame` whose columns conform to the **Gold
schema**. The contract is checked at the framework boundary (in `SinkRunner`),
so individual Sinks can trust the columns.

### Required columns

| Column | Polars dtype | Description |
|---|---|---|
| `chunk_id` | `pl.Utf8` | Globally unique chunk identifier (PK). |
| `text` | `pl.Utf8` | Original chunk text (may be empty). |
| `vector` | `pl.List(pl.Float32)` | Dense embedding. |

### Recommended columns (Gold-canonical, but optional)

| Column | Polars dtype | Description |
|---|---|---|
| `doc_id` | `pl.Utf8` | Source document identifier. |
| `model` | `pl.Utf8` | Embedding model id (e.g. `text-embedding-3-small`). |
| `content_hash` | `pl.Utf8` | Stable hash of the source text. |
| `embedded_at` | `pl.Datetime("us", tz="UTC")` | When the embedding was produced. |
| `metadata` | `pl.Struct` or `pl.Utf8` (JSON) | Arbitrary nested metadata. |
| `_change_type` | `pl.Utf8` | CDF action — `insert`, `update_postimage`, `delete`. |

### CDF row → Sink call mapping

| `_change_type` | Sink method called |
|---|---|
| `insert` | `upsert(df_subset)` |
| `update_postimage` | `upsert(df_subset)` |
| `delete` | `delete(chunk_ids)` |
| `update_preimage` | ignored (paired with `update_postimage`) |

The `SinkRunner` filters and groups CDF rows before dispatching, so each call to
`upsert` or `delete` is homogeneous.

---

## 3. The Abstract Base Class

```python
# lake4rag/sinks/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl


# --- Exceptions -----------------------------------------------------------
class SinkError(RuntimeError):
    """Base for all sink failures."""


class TransientSinkError(SinkError):
    """Retryable: rate limits, transient network, 5xx."""


class FatalSinkError(SinkError):
    """Non-retryable: schema mismatch, auth, quota exhausted."""


# --- Capabilities & Stats -------------------------------------------------
@dataclass(frozen=True)
class SinkCapabilities:
    """Runtime feature flags so the planner can pick the cheapest path."""
    native_upsert: bool = True
    native_delete_by_id: bool = True
    native_delete_by_filter: bool = False
    native_hybrid_search: bool = False
    nested_metadata: bool = False
    server_side_embedding: bool = False
    max_batch_size: int = 1_000
    recommended_batch_size: int = 500


@dataclass
class SinkWriteResult:
    """Outcome of a single sink write."""
    n_upserted: int = 0
    n_deleted: int = 0
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class SinkStats:
    """What a sink reports back from each operation (aggregated)."""
    rows_in: int = 0
    rows_written: int = 0
    rows_deleted: int = 0
    failures: int = 0
    bytes_written: int = 0
    elapsed_ms: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)

    def merge(self, other: "SinkStats") -> None:
        self.rows_in       += other.rows_in
        self.rows_written  += other.rows_written
        self.rows_deleted  += other.rows_deleted
        self.failures      += other.failures
        self.bytes_written += other.bytes_written
        self.elapsed_ms    += other.elapsed_ms
        for k, v in other.extras.items():
            if isinstance(v, (int, float)):
                self.extras[k] = self.extras.get(k, 0) + v
            else:
                self.extras[k] = v


# --- The ABC --------------------------------------------------------------
class BaseSink(ABC):
    """Push Gold rows into a target Vector DB.

    Required: ``ensure_schema``, ``upsert``, ``delete``, ``close``.
    Optional: ``delete_by_filter``, ``search``, ``health_check``.
    """

    name: str = "base"

    # ----- Capability declaration ------------------------------------
    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities()

    # ----- Required ---------------------------------------------------
    @abstractmethod
    def ensure_schema(self, *, dim: int) -> None:
        """Create / migrate the destination collection if needed.

        Called by ``SinkRunner`` once before the first write of a session
        (and also opportunistically if the sink raises a schema-mismatch
        error). Implementations MUST be idempotent and safe to call
        concurrently from multiple workers.
        """

    @abstractmethod
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        """Idempotent upsert of *rows* keyed by ``chunk_id``.

        ``rows`` follows the Gold contract above. The sink is free to
        ignore columns it doesn't care about. Implementations MUST treat
        a re-emission of the same ``chunk_id`` as overwrite-in-place,
        not duplicate-and-grow.
        """

    @abstractmethod
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        """Hard delete by primary key (``chunk_id``).

        Empty sequence is a no-op. Implementations MUST tolerate IDs that
        don't exist (return success, count = matched-and-deleted).
        """

    # ----- Optional ---------------------------------------------------
    def delete_by_filter(self, filter_dict: Mapping[str, Any]) -> SinkWriteResult:
        """Delete every record matching the metadata filter.

        Default raises ``NotImplementedError``; ``SinkRunner`` falls back
        to ``select-by-filter → delete-by-id`` when the sink does not
        advertise ``native_delete_by_filter=True``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement delete_by_filter; "
            "let SinkRunner emulate it via select+delete."
        )

    def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Top-k similarity search. Optional — used by tests / health."""
        raise NotImplementedError(f"{type(self).__name__} does not support search()")

    def health_check(self) -> bool:
        """Return True if the sink is reachable and writable."""
        return True

    def close(self) -> None:
        """Release any underlying client / connection. Reentrant."""

    # ----- Context-manager sugar -------------------------------------
    def __enter__(self) -> "BaseSink":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
```

---

## 4. Sink Registration

```python
# lake4rag/sinks/registry.py
from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from lake4rag.sinks.base import BaseSink

_T = TypeVar("_T", bound=type[BaseSink])

_REGISTRY: dict[str, type[BaseSink]] = {}


def register_sink(name: str) -> Callable[[_T], _T]:
    """Decorator to register a sink under one or more names."""
    def deco(cls: _T) -> _T:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"Sink name {name!r} already registered")
        _REGISTRY[name] = cls
        return cls
    return deco


def get_sink_class(name: str) -> type[BaseSink]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown sink {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available_sinks() -> list[str]:
    return sorted(_REGISTRY)
```

Users can then do:

```python
from lake4rag.sinks import register_sink, BaseSink

@register_sink("my_custom_db")
class MyCustomSink(BaseSink):
    ...
```

…and reference it from a YAML config (`sink: my_custom_db`).

---

## 5. The `SinkRunner` (framework side, not user-authored)

The `SinkRunner` is what the Pipeline calls; it is *not* part of the public
sink contract but every sink implementer should know what it does on their
behalf.

```python
# lake4rag/sinks/runner.py — sketch
class SinkRunner:
    """Drives a Sink from a CDF stream with retries, batching, and stats."""

    def __init__(
        self,
        sink: BaseSink,
        *,
        max_attempts: int = 5,
        backoff_base: float = 0.5,
        backoff_cap: float = 30.0,
    ) -> None:
        self.sink = sink
        self.cap = sink.capabilities
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap

    def run_batch(self, cdf: pl.DataFrame) -> SinkStats:
        stats = SinkStats(rows_in=cdf.height)
        for action, group in cdf.group_by("_change_type"):
            if action in ("insert", "update_postimage"):
                stats.merge(self._upsert_with_retry(group))
            elif action == "delete":
                ids = group["chunk_id"].to_list()
                stats.merge(self._delete_with_retry(ids))
        return stats

    def _upsert_with_retry(self, df: pl.DataFrame) -> SinkStats:
        chunks = self._shard(df, self.cap.recommended_batch_size)
        stats = SinkStats()
        for shard in chunks:
            for attempt in range(1, self.max_attempts + 1):
                t0 = time.perf_counter()
                try:
                    res = self.sink.upsert(shard)
                except TransientSinkError as e:
                    self._sleep_backoff(attempt)
                    continue
                except FatalSinkError:
                    stats.failures += shard.height
                    raise
                else:
                    stats.rows_written += res.n_upserted
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000
                    break
            else:
                stats.failures += shard.height
        return stats

    def _delete_with_retry(self, ids: list[str]) -> SinkStats:
        stats = SinkStats()
        for shard in _chunk(ids, self.cap.recommended_batch_size):
            for attempt in range(1, self.max_attempts + 1):
                try:
                    res = self.sink.delete(shard)
                except TransientSinkError:
                    self._sleep_backoff(attempt)
                    continue
                except FatalSinkError:
                    stats.failures += len(shard)
                    raise
                else:
                    stats.rows_deleted += res.n_deleted
                    break
            else:
                stats.failures += len(shard)
        return stats

    def _sleep_backoff(self, attempt: int) -> None:
        sleep = min(self.backoff_cap, self.backoff_base * (2 ** (attempt - 1)))
        time.sleep(sleep + random.uniform(0, sleep * 0.1))   # +jitter

    def _shard(self, df: pl.DataFrame, n: int) -> list[pl.DataFrame]:
        return [df.slice(i, n) for i in range(0, df.height, n)]
```

### Contract notes for sink authors

- **Raise `TransientSinkError` for retryable failures** (HTTP 429/5xx,
  connection drops, gRPC `UNAVAILABLE`). The runner backs off and retries.
- **Raise `FatalSinkError` for everything else.** The pipeline reports it
  and stops.
- **Ignore unknown columns.** `df.iter_rows(named=True)` and `dict.get(...)`
  patterns make this trivial.
- **Be reentrant.** `ensure_schema` may be called more than once, especially
  in test suites that recreate fixtures.

---

## 6. Error Handling — Taxonomy & Recipes

| Underlying error class | Map to | Notes |
|---|---|---|
| HTTP 408, 429, 502, 503, 504 | `TransientSinkError` | Retry with backoff. |
| HTTP 401, 403 | `FatalSinkError` | Auth — no point retrying. |
| HTTP 400 (bad payload) | `FatalSinkError` | Schema mismatch. |
| HTTP 409 (conflict) | Usually a benign "exists" — return success. |
| Connection refused / timeout | `TransientSinkError` | Retry. |
| gRPC `UNAVAILABLE`, `RESOURCE_EXHAUSTED` | `TransientSinkError` | Retry. |
| gRPC `INVALID_ARGUMENT`, `FAILED_PRECONDITION` | `FatalSinkError` | Don't retry. |
| Driver-level `OperationalError` | `TransientSinkError` | Stale connection. |

A reusable wrapper:

```python
def _classify(e: Exception) -> SinkError:
    msg = str(e)
    if isinstance(e, (TimeoutError, ConnectionError)):
        return TransientSinkError(msg)
    status = getattr(e, "status_code", None) or getattr(e, "status", None)
    if status in (408, 429, 500, 502, 503, 504):
        return TransientSinkError(msg)
    if status in (401, 403, 404, 400):
        return FatalSinkError(msg)
    return FatalSinkError(msg)
```

---

## 7. Retry, Backoff, & Idempotency Discipline

- **Exponential backoff** with full jitter (`base=0.5s`, cap `30s`, max
  attempts `5`) is the framework default. Sinks may override per-instance.
- **Idempotency.** The same `chunk_id` may be replayed up to `max_attempts +
  retries upstream` times. Always rely on:
  - **`chunk_id` as PK** (Postgres / Mongo unique index / Qdrant point ID
    derived from `chunk_id` / Pinecone vector id / Chroma id / Weaviate UUID5
    / Azure key field / ES `_id`).
  - **Whole-record overwrite** semantics (`merge_or_upload`, `replace`,
    `doc_as_upsert`, etc.). Never partial updates from CDF.
- **Tombstones.** A `delete` must be idempotent — receiving an unknown
  `chunk_id` returns success. None of our nine target DBs raise on missing
  IDs at the sink level if we use the bulk delete API.

---

## 8. Pagination & Batching at the Framework Level

- **Reads (CDF).** `SinkRunner` already receives a Polars DataFrame; it
  shards into `cap.recommended_batch_size` slices.
- **Writes.** Each slice becomes one call to `upsert` / `delete`. If a sink
  has a smaller server limit (e.g. Pinecone 100), it can re-shard internally.
- **Concurrency.** Default is sequential per-shard. A `concurrency=N` knob
  in `SinkRunner` enables `asyncio.gather` over async sinks; sync sinks fall
  back to a `ThreadPoolExecutor`.
- **Backpressure.** When the runner sees ≥1 `TransientSinkError` per N
  shards it halves the active concurrency for the next minute (AIMD-style).

---

## 9. Skeleton: `PgVectorSink` (the reference implementation)

```python
# lake4rag/sinks/pgvector.py
from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import polars as pl
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("pgvector")
@register_sink("postgres")
class PgVectorSink(BaseSink):
    """Reference implementation. ~250 LOC including connection pooling."""

    name = "pgvector"

    def __init__(
        self,
        *,
        dsn: str,
        table: str = "lake4rag_chunks",
        schema: str = "public",
        distance: str = "cosine",
        index_kind: str = "hnsw",            # "hnsw" | "ivfflat" | "none"
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 64,
        ivfflat_lists: int = 1_000,
        pool_min: int = 2,
        pool_max: int = 10,
    ) -> None:
        self._dsn = dsn
        self._fqn = f'"{schema}"."{table}"'
        self._distance = distance
        self._index_kind = index_kind
        self._hnsw_m = hnsw_m
        self._hnsw_efc = hnsw_ef_construction
        self._ivf_lists = ivfflat_lists
        self._dim: int | None = None
        self._pool = ConnectionPool(
            dsn, min_size=pool_min, max_size=pool_max,
            configure=register_vector, open=True,
        )

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=5_000,
            max_batch_size=50_000,
        )

    @contextmanager
    def _conn(self):
        try:
            with self._pool.connection() as conn:
                yield conn
        except psycopg.OperationalError as e:
            raise TransientSinkError(str(e)) from e
        except psycopg.Error as e:
            raise FatalSinkError(str(e)) from e

    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim
        op_class = {
            "cosine": "vector_cosine_ops",
            "l2":     "vector_l2_ops",
            "inner":  "vector_ip_ops",
        }[self._distance]
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._fqn} (
                    chunk_id     TEXT PRIMARY KEY,
                    doc_id       TEXT NOT NULL,
                    text         TEXT NOT NULL,
                    embedding    vector({dim}) NOT NULL,
                    model        TEXT,
                    content_hash TEXT,
                    embedded_at  TIMESTAMPTZ,
                    metadata     JSONB
                );
                """
            )
            if self._index_kind == "hnsw":
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS {self._fqn.replace('"', '')}_hnsw
                    ON {self._fqn}
                    USING hnsw (embedding {op_class})
                    WITH (m = {self._hnsw_m}, ef_construction = {self._hnsw_efc});
                    """
                )
            elif self._index_kind == "ivfflat":
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS {self._fqn.replace('"', '')}_ivf
                    ON {self._fqn}
                    USING ivfflat (embedding {op_class})
                    WITH (lists = {self._ivf_lists});
                    """
                )
            conn.commit()

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        if self._dim is None:
            self.ensure_schema(dim=len(rows["vector"][0]))

        records = [
            (
                r["chunk_id"],
                r.get("doc_id"),
                r.get("text"),
                list(r["vector"]),
                r.get("model"),
                r.get("content_hash"),
                r.get("embedded_at"),
                json.dumps(r.get("metadata") or {}, default=str),
            )
            for r in rows.iter_rows(named=True)
        ]
        sql = f"""
            INSERT INTO {self._fqn}
                (chunk_id, doc_id, text, embedding, model, content_hash, embedded_at, metadata)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id       = EXCLUDED.doc_id,
                text         = EXCLUDED.text,
                embedding    = EXCLUDED.embedding,
                model        = EXCLUDED.model,
                content_hash = EXCLUDED.content_hash,
                embedded_at  = EXCLUDED.embedded_at,
                metadata     = EXCLUDED.metadata;
        """
        with self._conn() as conn, conn.cursor() as cur:
            cur.executemany(sql, records)
            conn.commit()
        return SinkWriteResult(n_upserted=len(records))

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self._fqn} WHERE chunk_id = ANY(%s::text[]);",
                (list(chunk_ids),),
            )
            n = cur.rowcount
            conn.commit()
        return SinkWriteResult(n_deleted=int(n or 0))

    def delete_by_filter(self, filter_dict: dict[str, Any]) -> SinkWriteResult:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self._fqn} WHERE metadata @> %s::jsonb;",
                (json.dumps(filter_dict),),
            )
            n = cur.rowcount
            conn.commit()
        return SinkWriteResult(n_deleted=int(n or 0))

    def health_check(self) -> bool:
        try:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                return cur.fetchone() == (1,)
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._pool.close()
        except Exception:
            pass
```

This file is the canonical "what does a Sink look like" reference. It is small,
ergonomic, and exposes every public surface that `SinkRunner` and tests depend
on.

---

## 10. Adding Your Own Sink — Recipe

```python
# my_project/lake4rag_sinks/redisvl.py
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
from redis import Redis

from lake4rag.sinks.base import (
    BaseSink, FatalSinkError, SinkCapabilities, SinkWriteResult, TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("redisvl")
class RedisVLSink(BaseSink):
    name = "redisvl"

    def __init__(self, *, url: str, index: str = "lake4rag") -> None:
        self._client = Redis.from_url(url)
        self._index = index
        self._dim: int | None = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=False,
            recommended_batch_size=200,
            max_batch_size=1_000,
        )

    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim
        # FT.CREATE … VECTOR HNSW …
        ...

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        pipe = self._client.pipeline(transaction=False)
        for r in rows.iter_rows(named=True):
            pipe.hset(
                f"{self._index}:{r['chunk_id']}",
                mapping={
                    "doc_id": r.get("doc_id") or "",
                    "text":   r.get("text") or "",
                    "embedding": _to_blob(r["vector"]),
                },
            )
        try:
            pipe.execute()
        except Exception as e:
            raise _classify(e) from e
        return SinkWriteResult(n_upserted=rows.height)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        keys = [f"{self._index}:{c}" for c in chunk_ids]
        n = self._client.delete(*keys)
        return SinkWriteResult(n_deleted=n)

    def close(self) -> None:
        self._client.close()
```

Steps:

1. **Pick your unique sink name** (`redisvl` above) and decorate the class with
   `@register_sink("name")`. You can register multiple aliases.
2. **Inherit from `BaseSink`** and implement the four required methods.
3. **Map your client errors to `TransientSinkError` / `FatalSinkError`**.
4. **Set `SinkCapabilities` honestly.** If you set `native_delete_by_filter =
   True`, `SinkRunner` will trust you and call `delete_by_filter` instead of
   emulating it.
5. **Choose deterministic IDs.** If your backend requires int / UUID IDs,
   derive them from `chunk_id` (e.g. `uuid.uuid5(NAMESPACE_OID, chunk_id)`)
   and *also* store the original `chunk_id` in metadata.
6. **Plug into Lake4Rag**:

```yaml
# lake4rag.yaml
sinks:
  - kind: redisvl
    options:
      url: redis://localhost:6379
      index: lake4rag
```

Lake4Rag will instantiate your class via the registry — no fork required.

---

## 11. Testing Checklist for a New Sink

A custom sink should pass the following acceptance suite (we ship it as
`lake4rag.testing.sink_acceptance`):

| Test | What it asserts |
|---|---|
| `test_ensure_schema_idempotent` | Calling `ensure_schema(dim=N)` twice in a row succeeds. |
| `test_upsert_then_search` | After `upsert`, top-k search returns the inserted vector. |
| `test_upsert_replays_dont_dup` | Replay the same batch 3× → row count unchanged. |
| `test_delete_by_id` | After `delete(chunk_ids)` the rows are gone. |
| `test_delete_unknown_id` | Deleting a non-existent id is a no-op (no exception). |
| `test_partial_failure_continues` | Batch with one bad row reports `failures=1`, others succeed. |
| `test_concurrent_upserts` | Two threads upserting the same chunk_id end up with the *latest* vector. |
| `test_capabilities_match_implementation` | If `native_delete_by_filter=True`, the method is implemented. |
| `test_health_check_truthy` | `health_check()` returns True when reachable. |
| `test_close_is_reentrant` | `close()` may be called more than once. |

A new sink only needs to provide a fixture that yields a connected instance —
the suite is the rest.

---

## 12. Open Design Questions for v0.1 → v0.2

1. **Async vs sync.** Today `BaseSink` is sync; the runner uses threads for
   parallelism. We should decide if v0.2 introduces an `AsyncBaseSink` mirror
   or pushes everything to async with sync wrappers. (Lean: async-first in
   v0.2, given Polars is fine in either.)
2. **Server-side embedding.** Some sinks (Atlas, Weaviate, Azure AI Search,
   Pinecone Inference) can embed text on insert. Should we expose a
   `Sink.supports_text_only_upsert()` and skip the embedder stage? Likely
   yes, gated behind `SinkCapabilities.server_side_embedding=True`.
3. **`search` standardization.** `BaseSink.search` returns a Polars DataFrame
   today; once we have ≥3 sinks implementing it we can lock the schema
   (`chunk_id`, `score`, `text`, `metadata`).
4. **Multi-vector & sparse.** Several backends support multi-vector points.
   We may want `pl.Struct({"dense": ..., "sparse": ...})` as the native
   `vector` column shape in v0.2.
5. **Schema migrations.** `ensure_schema` is currently CREATE-IF-NOT-EXISTS.
   For evolving customer environments (dim change, distance change) we need
   a `migrate_schema(...)` hook with explicit user opt-in.

---

## References

- Lake4Rag existing `BaseSink` source — `src/lake4rag/sinks/base.py`
- Lake4Rag existing `PgVectorSink` source — `src/lake4rag/sinks/pgvector.py`
- Companion sink docs in this folder:
  - `01-pgvector.md`
  - `02-mongodb-atlas.md`
  - `03-milvus.md`
  - `04-qdrant.md`
  - `05-pinecone.md`
  - `06-weaviate.md`
  - `07-chromadb.md`
  - `08-elasticsearch.md`
  - `09-azure-ai-search.md`
  - `10-comparison-matrix.md`
- Polars DataFrame docs — <https://docs.pola.rs/user-guide/concepts/data-types/overview/>
- Delta Change Data Feed (CDF) — <https://docs.delta.io/latest/delta-change-data-feed.html>
