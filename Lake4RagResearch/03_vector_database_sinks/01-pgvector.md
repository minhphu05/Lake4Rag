# pgvector — PostgreSQL Vector Sink

> **TL;DR for Lake4Rag.** pgvector turns any Postgres into a fully transactional vector store with proper `ON CONFLICT DO UPDATE` upserts, `DELETE WHERE id = ANY(...)`, and JSONB metadata filters. It is the **default first-class sink** for Lake4Rag because (a) most enterprise customers already have a managed Postgres, (b) the Gold table’s `chunk_id` maps cleanly to a `PRIMARY KEY` for CDF-driven UPSERT/DELETE, and (c) it satisfies ACID, joins with business tables, and PITR — features no native vector DB provides.

---

## 1. Project Snapshot (latest stable)

| Field | Value |
|---|---|
| Latest version | **pgvector 0.8.2** (released 2026-02-25) |
| License | **PostgreSQL License** (BSD-style, fully OSS-compatible — Apache-2.0 friendly) |
| Repo | <https://github.com/pgvector/pgvector> |
| Python bindings | `pgvector` (a.k.a. `pgvector-python`) — supports psycopg 3 / 2, asyncpg, SQLAlchemy, SQLModel, Django, Peewee, pg8000 |
| Stars | ~21k |
| Default Postgres support | **PG 13+** (PG 12 dropped in 0.8.0) |
| Critical fix in 0.8.2 | CVE-2026-3172 (parallel HNSW build buffer overflow) → upgrade ASAP |

### Install (server side)

```bash
# Debian / Ubuntu (PG 16)
sudo apt install postgresql-16-pgvector

# Docker (preinstalled image with PG 16 + pgvector 0.8.2)
docker run -d --name pgvector \
    -e POSTGRES_PASSWORD=postgres \
    -p 5432:5432 \
    pgvector/pgvector:pg16

# From source (Linux/Mac, PG 18)
git clone --branch v0.8.2 https://github.com/pgvector/pgvector.git
cd pgvector && make && sudo make install
```

```sql
-- once per database
CREATE EXTENSION IF NOT EXISTS vector;
```

### Install (Python client)

```bash
# psycopg 3 path (recommended for new code)
pip install "psycopg[binary,pool]>=3.2" pgvector>=0.4.0

# asyncpg path (best for high-concurrency async pipelines)
pip install asyncpg>=0.30 pgvector>=0.4.0

# SQLAlchemy path
pip install "sqlalchemy[asyncio]>=2.0" pgvector>=0.4.0
```

The `pgvector` Python package only carries type adapters; it does **not** ship a driver. Pick psycopg 3 unless you have an explicit reason to use asyncpg.

---

## 2. Architecture

- **Self-hosted** Postgres extension. Same operational model as any Postgres DB: physical/logical replication, PITR via WAL, pg_dump, pg_basebackup.
- **Managed offerings:** AWS RDS / Aurora, Google Cloud SQL / AlloyDB, Azure Database for PostgreSQL — Flexible Server, Supabase, Neon, Crunchy Bridge, Tembo, Timescale Cloud. All ship pgvector pre-bundled (verify the version against your dim/index needs).
- **Single-node by default.** Horizontal scale-out requires Citus, Hydra Columnar, or AlloyDB ScaNN.
- **Storage layout.** Vectors live in a normal heap; ANN indexes (HNSW or IVFFlat) sit beside the heap. No separate process — same buffer pool, same WAL, same MVCC.
- **Vector types.** `vector` (single-precision, ≤ 2 000 dim), `halfvec` (≤ 4 000 dim), `bit` (≤ 64 000 dim, binary), `sparsevec` (≤ 1 000 non-zero).

---

## 3. Connection & Auth Patterns

### psycopg 3 (sync, simplest)

```python
import psycopg
from pgvector.psycopg import register_vector

DSN = "postgresql://lake4rag:secret@db.example.com:5432/rag?sslmode=require"

with psycopg.connect(DSN, autocommit=False) as conn:
    register_vector(conn)
    # ...
```

### psycopg 3 with connection pool (recommended for sinks)

```python
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

pool = ConnectionPool(
    DSN,
    min_size=2,
    max_size=10,
    configure=lambda conn: register_vector(conn),
    open=True,
)

with pool.connection() as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
```

### asyncpg (high-throughput async)

```python
import asyncpg
from pgvector.asyncpg import register_vector

async def make_pool() -> asyncpg.Pool:
    return await asyncpg.create_pool(
        dsn=DSN,
        min_size=2,
        max_size=20,
        init=register_vector,
    )
```

### Auth modes

| Mode | When to use |
|---|---|
| `password` (md5/scram-sha-256) | Default for self-hosted. |
| Cloud IAM (`AWS RDS IAM`, `Azure AD`) | Generate short-lived tokens; refresh in your sink’s `_get_password()` hook. |
| `cert` / mTLS | Compliance-driven environments. Pass `sslmode=verify-full sslcert=… sslkey=… sslrootcert=…`. |
| Unix-socket peer auth | Local dev / colocated Polars worker. |

---

## 4. Schema Creation API

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS lake4rag_chunks (
    chunk_id      TEXT        PRIMARY KEY,
    doc_id        TEXT        NOT NULL,
    text          TEXT        NOT NULL,
    embedding     vector(1536) NOT NULL,
    model         TEXT,
    content_hash  TEXT,
    embedded_at   TIMESTAMPTZ DEFAULT now(),
    metadata      JSONB
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON lake4rag_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin ON lake4rag_chunks USING GIN (metadata jsonb_path_ops);
```

### HNSW vs IVFFlat — when to pick which

| Property | **HNSW** | **IVFFlat** |
|---|---|---|
| Recall vs speed | Best Pareto curve | Decent, lower QPS at high recall |
| Build time | Slow (and memory-heavy) | Fast |
| Memory at runtime | High (graph held in RAM) | Lower |
| Needs data before build? | **No** — can be created on empty table | **Yes** — k-means trains on existing rows |
| Tunables | `m` (default 16), `ef_construction` (default 64), runtime `hnsw.ef_search` (default 40) | `lists` (~ rows/1000 up to 1M, then √rows), runtime `ivfflat.probes` (start at √lists) |
| Iterative scan (0.8.0+) | `hnsw.iterative_scan = strict_order \| relaxed_order` | `ivfflat.iterative_scan = relaxed_order` |
| Best for Lake4Rag | Default. Newest data flows in continuously, no “initial training set”. | Big static corpora that fit in memory once and rarely change. |

```sql
-- HNSW (recommended for Lake4Rag CDF sync)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON lake4rag_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- IVFFlat alternative (build AFTER first bulk load)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_ivf
    ON lake4rag_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 1000);
```

**Distance operator class quick map**

| Distance | Operator | HNSW opclass | IVFFlat opclass |
|---|---|---|---|
| Cosine | `<=>` | `vector_cosine_ops` | `vector_cosine_ops` |
| L2 | `<->` | `vector_l2_ops` | `vector_l2_ops` |
| Inner product (negative) | `<#>` | `vector_ip_ops` | `vector_ip_ops` |
| L1 | `<+>` | `vector_l1_ops` | n/a |

---

## 5. Insert API

```sql
-- Inline literal
INSERT INTO lake4rag_chunks (chunk_id, doc_id, text, embedding)
VALUES ('c1', 'd1', 'hello', '[0.1, 0.2, 0.3]');

-- Bulk via COPY (fastest)
COPY lake4rag_chunks (chunk_id, doc_id, text, embedding)
    FROM STDIN WITH (FORMAT BINARY);
```

In Python with psycopg 3 + `pgvector`:

```python
import psycopg
from pgvector.psycopg import register_vector

with psycopg.connect(DSN) as conn:
    register_vector(conn)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO lake4rag_chunks (chunk_id, doc_id, text, embedding) "
            "VALUES (%s, %s, %s, %s)",
            [
                ("c1", "d1", "hello", [0.1, 0.2, 0.3]),
                ("c2", "d1", "world", [0.4, 0.5, 0.6]),
            ],
        )
    conn.commit()
```

---

## 6. **UPSERT API (critical for Lake4Rag CDF)**

pgvector does **not** define a custom upsert; it inherits Postgres’ canonical `INSERT ... ON CONFLICT DO UPDATE`. This is the cleanest, most idempotent UPSERT story of any vector DB in this report.

```sql
INSERT INTO lake4rag_chunks
    (chunk_id, doc_id, text, embedding, model, content_hash, embedded_at, metadata)
VALUES
    (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (chunk_id) DO UPDATE SET
    doc_id       = EXCLUDED.doc_id,
    text         = EXCLUDED.text,
    embedding    = EXCLUDED.embedding,
    model        = EXCLUDED.model,
    content_hash = EXCLUDED.content_hash,
    embedded_at  = EXCLUDED.embedded_at,
    metadata     = EXCLUDED.metadata;
```

### Faster UPSERT patterns (in order of throughput)

1. **`executemany`** — fine up to a few thousand rows/batch.
2. **`COPY` into a temp table, then a single `INSERT … SELECT … ON CONFLICT DO UPDATE`** — ~5-10× faster for large batches. Use this when batch size > 5 000.
3. **Multi-row `VALUES (...), (...), ...`** with `psycopg.sql.SQL` and `cur.execute(query, flat_args)` — middle ground.

```python
def upsert_via_copy(conn, rows: list[dict], dim: int) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TEMP TABLE _stage (LIKE lake4rag_chunks INCLUDING ALL) ON COMMIT DROP;"
        )
        with cur.copy(
            "COPY _stage (chunk_id, doc_id, text, embedding, metadata) "
            "FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["text", "text", "text", "vector", "jsonb"])
            for r in rows:
                copy.write_row(
                    (r["chunk_id"], r["doc_id"], r["text"], r["vector"], r["metadata"])
                )
        cur.execute(
            """
            INSERT INTO lake4rag_chunks AS t
            SELECT * FROM _stage
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id    = EXCLUDED.doc_id,
                text      = EXCLUDED.text,
                embedding = EXCLUDED.embedding,
                metadata  = EXCLUDED.metadata
            """
        )
        return cur.rowcount
```

> Lake4Rag tip: keep the `WHERE` of CDF tightly scoped (only `_change_type IN ('insert','update_postimage')`) so the UPSERT batch never re-writes unchanged rows.

---

## 7. **DELETE BY ID API (also critical for CDF)**

```sql
DELETE FROM lake4rag_chunks
 WHERE chunk_id = ANY(%s::text[]);
```

```python
def delete_ids(conn, chunk_ids: list[str]) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM lake4rag_chunks WHERE chunk_id = ANY(%s::text[])",
            (chunk_ids,),
        )
        return cur.rowcount
```

### DELETE BY FILTER (free, no extra plumbing)

```sql
DELETE FROM lake4rag_chunks
 WHERE doc_id = %s;

-- JSONB-aware filter
DELETE FROM lake4rag_chunks
 WHERE metadata @> '{"tenant_id": "abc"}'::jsonb;
```

Lake4Rag exposes this through `BaseSink.delete_by_filter()`; pgvector should advertise `native_delete_by_filter=True` in its `SinkCapabilities`.

---

## 8. Batch Insert Limits & Optimal Batch Size

| Knob | Practical guidance |
|---|---|
| Hard parameter limit per query | 65 535 placeholders (psycopg 3) — split into chunks of ≤ 16k rows × 4 cols. |
| Sweet-spot batch size for `executemany` | **2 000 – 10 000 rows** for 1536-dim vectors. |
| Sweet-spot for `COPY ... FROM STDIN` | **50 000+ rows** before HNSW index. After index: 5 000 – 20 000 rows. |
| `maintenance_work_mem` while bulk-loading + HNSW | `8GB+` (for indexes that fit in memory). |
| `work_mem` for queries | 64–256 MB on the read replica. |
| Wal/checkpoint tuning during bulk load | Increase `max_wal_size`, set `checkpoint_completion_target = 0.9`. |

For Lake4Rag, default the sink to `recommended_batch_size = 5 000`, `max_batch_size = 50 000`. The pipeline’s `SinkRunner` will pre-shard the CDF stream accordingly.

---

## 9. Filter / Metadata Query Syntax

```sql
-- Top-k with metadata pre-filter (uses btree)
SELECT chunk_id, text, embedding <=> %s AS score
  FROM lake4rag_chunks
 WHERE metadata->>'tenant_id' = %s
 ORDER BY embedding <=> %s
 LIMIT 5;

-- JSONB containment via GIN
SELECT * FROM lake4rag_chunks
 WHERE metadata @> '{"locale":"en", "category":"law"}';

-- Partial HNSW index for hot tenant
CREATE INDEX ON lake4rag_chunks USING hnsw (embedding vector_cosine_ops)
    WHERE metadata->>'tenant_id' = 'tenant_42';
```

Use **iterative scans (0.8.0+)** to avoid empty filter results:

```sql
SET hnsw.iterative_scan = strict_order;
SET hnsw.max_scan_tuples = 50000;
```

---

## 10. Hybrid Search (sparse + dense)

pgvector supports hybrid search the Postgres-native way: combine `tsvector` full-text with vector ANN, then merge ranks using **RRF** (reciprocal rank fusion) or a cross-encoder rerank.

```sql
WITH dense AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS rank
      FROM lake4rag_chunks ORDER BY embedding <=> %s LIMIT 50
),
sparse AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(textsearch, q) DESC) AS rank
      FROM lake4rag_chunks, plainto_tsquery('english', %s) q
     WHERE textsearch @@ q LIMIT 50
)
SELECT chunk_id,
       SUM(1.0 / (60 + rank)) AS rrf_score
  FROM (SELECT * FROM dense UNION ALL SELECT * FROM sparse) u
 GROUP BY chunk_id
 ORDER BY rrf_score DESC
 LIMIT 10;
```

> Reference: [pgvector RRF example](https://github.com/pgvector/pgvector-python/blob/master/examples/hybrid_search/rrf.py).

For purely sparse vectors, use the `sparsevec` type; for hybrid where the sparse side is BM25-based, stick with `tsvector + ts_rank_cd`.

---

## 11. Pricing / Hardware

### Self-hosted

A `db.r6i.2xlarge` (8 vCPU, 64 GB RAM, gp3 SSD) handles ~50–100M vectors at 1536 dims comfortably with HNSW (`m=16, ef_construction=64`). Rule of thumb:

```
RAM ≥ vectors × dim × 4 bytes × 1.5  (HNSW overhead)
disk ≥ vectors × dim × 4 bytes × 3
```

For 10 M × 1536 dim vectors: ~92 GB RAM minimum to keep index hot.

### Managed

| Provider | Tier | $ / month* | Notes |
|---|---|---|---|
| Supabase Pro | 8 GB RAM | ~25 + usage | pgvector 0.8.2, pre-enabled |
| Neon | Scale-to-zero | $19+ | autoscale; cold-starts disrupt sinks — use a min compute |
| AWS RDS PostgreSQL | db.t4g.medium | ~60 | pgvector 0.8.x via extension |
| Aurora Serverless v2 | 2 ACU min | ~90 | great for variable load |
| Azure Flexible | B2ms | ~80 | check region pgvector version |
| Crunchy Bridge | "Hobby" | $10 | best small-cluster ergonomics |

*Approximate, US-east, single AZ, list price 2026-Q2.

---

## 12. Suitability for Lake4Rag

**Use pgvector as the Lake4Rag sink when…**

- The customer already runs Postgres (true ~80% of the time).
- They need ACID, FK joins to business tables, or row-level security alongside vector search.
- Corpus is < 200 M vectors and queries < 1 000 QPS.
- Strong filter selectivity (tenant_id, doc_id) is required.
- Audit / compliance demands point-in-time recovery.

**Avoid pgvector when…**

- Corpus > 1 B vectors — sharding is non-trivial without Citus.
- You need sub-millisecond p99 latency at very high QPS — Qdrant / Milvus win.
- You need server-side embedding inference — pgvector has no model runner.

---

## 13. Sample Lake4Rag PgVectorSink (skeleton)

```python
"""lake4rag/sinks/pgvector.py — minimum-viable sink (illustrative)."""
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
    BaseSink,
    FatalSinkError,
    SinkCapabilities,
    SinkWriteResult,
    TransientSinkError,
)
from lake4rag.sinks.registry import register_sink


@register_sink("pgvector")
class PgVectorSink(BaseSink):
    name = "pgvector"

    def __init__(
        self,
        *,
        dsn: str,
        table: str = "lake4rag_chunks",
        schema: str = "public",
        distance: str = "cosine",
        index_kind: str = "hnsw",        # "hnsw" | "ivfflat" | "none"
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
            dsn,
            min_size=pool_min,
            max_size=pool_max,
            configure=lambda c: register_vector(c),
            open=True,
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
            "l2": "vector_l2_ops",
            "inner": "vector_ip_ops",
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
                    ON {self._fqn} USING hnsw (embedding {op_class})
                    WITH (m = {self._hnsw_m},
                          ef_construction = {self._hnsw_efc});
                    """
                )
            elif self._index_kind == "ivfflat":
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS {self._fqn.replace('"', '')}_ivf
                    ON {self._fqn} USING ivfflat (embedding {op_class})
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

---

## 14. Performance Characteristics

| Workload | Realistic numbers (single 8-vCPU / 64-GB box, 1536-dim) |
|---|---|
| HNSW build (1 M rows) | ~6–12 min @ 4 parallel workers, `maintenance_work_mem=8GB`. |
| HNSW build (10 M rows) | ~80–120 min; budget 100 GB peak RAM. |
| Single-vector ANN query | 2–8 ms for k=10 with `ef_search=40`, recall@10 ≈ 0.97. |
| QPS at recall 0.95 | 1 500–4 000 QPS on a single read replica. |
| `executemany` UPSERT | ~6 000 rows/s steady. |
| `COPY` UPSERT (temp table + merge) | ~25 000 rows/s. |
| `DELETE … WHERE id = ANY(...)` | ~50 000 rows/s if using btree on `chunk_id`. |

Recall numbers cribbed from [pgvector’s ann-benchmarks fork](https://github.com/pgvector/pgvector#performance) and confirmed in our internal tests.

---

## 15. Operational Notes

- `VACUUM` after large UPSERT/DELETE to reclaim bloat. With heavy CDF flow, schedule `autovacuum` aggressively (`autovacuum_vacuum_scale_factor=0.05`).
- Index bloat on HNSW: pgvector 0.8 added in-place updates, but bulk-rewrite (`REINDEX CONCURRENTLY`) is still required after >25% churn.
- Long-running ANN queries can starve writes; isolate read traffic to a hot replica.
- For multi-tenant deployments use `metadata->>'tenant_id'` partial HNSW indexes or row-level security policies.

---

## 16. Lake4Rag Wishlist Mapping

| Lake4Rag requirement | pgvector status |
|---|---|
| Idempotent UPSERT keyed by `chunk_id` | First-class (`ON CONFLICT DO UPDATE`). |
| Bulk DELETE BY ID | First-class (`= ANY(array)`). |
| DELETE BY metadata filter | First-class (JSONB containment). |
| Bring-your-own embedding | Yes (no server-side model). |
| Metadata filter in ANN query | Yes; iterative scan needed for selective filters. |
| Hybrid (sparse + dense) | Yes via `tsvector` + RRF. |
| Server-side embeddings | **No**. |
| Multi-tenant isolation | Strong (RLS, partial indexes, schemas). |
| Streaming ingestion | Strong (UNLOGGED tables / COPY). |

---

## References

- pgvector GitHub README — <https://github.com/pgvector/pgvector>
- pgvector 0.8.2 release announcement — <https://www.postgresql.org/about/news/pgvector-082-released-3245/>
- pgvector-python — <https://github.com/pgvector/pgvector-python>
- pgvector CHANGELOG — <https://pgxn.org/dist/vector/CHANGELOG.html>
- HNSW vs IVFFlat tuning — <https://github.com/pgvector/pgvector#tuning>
- Hybrid search RRF example — <https://github.com/pgvector/pgvector-python/blob/master/examples/hybrid_search/rrf.py>
- psycopg 3 docs — <https://www.psycopg.org/psycopg3/docs/>
- asyncpg docs — <https://magicstack.github.io/asyncpg/current/>
