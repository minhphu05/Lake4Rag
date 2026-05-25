# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""PostgreSQL + pgvector sink.

Best for projects that want ACID semantics, joins between vectors and
business tables, and a familiar relational ops story.
"""

from __future__ import annotations

import json
from typing import Any

import polars as pl

from lake4rag.sinks.base import (
    BaseSink,
    SinkCapabilities,
    SinkWriteResult,
)
from lake4rag.sinks.registry import register_sink
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


@register_sink("pgvector")
@register_sink("postgres")
class PgVectorSink(BaseSink):
    """Materialise Gold rows into a PostgreSQL table backed by ``pgvector``.

    Args:
        connection_string: Standard libpq URI, e.g.
            ``"postgresql://user:pwd@host:5432/dbname"``.
        table: Destination table name. Created automatically.
        schema: Postgres schema. Defaults to ``"public"``.
        distance: One of ``"cosine"`` (default), ``"l2"``, ``"inner"``.
        index_lists: ``ivfflat`` ``lists`` parameter when creating the
            ANN index. Use ``None`` to skip index creation (good for
            dev / very small corpora).
    """

    name = "pgvector"

    _DISTANCE_OPS = {
        "cosine": "vector_cosine_ops",
        "l2": "vector_l2_ops",
        "inner": "vector_ip_ops",
    }
    _DISTANCE_OPERATOR = {
        "cosine": "<=>",
        "l2": "<->",
        "inner": "<#>",
    }

    def __init__(
        self,
        *,
        connection_string: str,
        table: str = "lake4rag_chunks",
        schema: str = "public",
        distance: str = "cosine",
        index_lists: int | None = 100,
    ) -> None:
        try:
            import psycopg  # noqa: F401  -- importability check
            from pgvector.psycopg import register_vector  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "PgVectorSink requires the 'pgvector' extra. "
                "Install with: pip install 'lake4rag[pgvector]'"
            ) from e

        if distance not in self._DISTANCE_OPS:
            raise ValueError(
                f"distance must be one of {list(self._DISTANCE_OPS)}, got {distance!r}"
            )

        self._dsn = connection_string
        self._table = table
        self._schema = schema
        self._distance = distance
        self._index_lists = index_lists
        self._dim: int | None = None
        self._fqn = f'"{schema}"."{table}"'
        self._meta_fqn = f'"{schema}"."lake4rag_meta"'

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=10_000,
            max_batch_size=100_000,
        )

    # ------------------------------------------------------------------
    # Watermark stored sink-side in a tiny lake4rag_meta table
    # ------------------------------------------------------------------
    def _ensure_meta_table(self, conn) -> None:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._meta_fqn} (
                    sink_name   TEXT NOT NULL,
                    key         TEXT NOT NULL,
                    value       TEXT NOT NULL,
                    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY (sink_name, key)
                );
                """
            )

    def read_watermark(self) -> int | None:
        import psycopg

        try:
            with psycopg.connect(self._dsn) as conn:
                self._ensure_meta_table(conn)
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT value FROM {self._meta_fqn} "
                        "WHERE sink_name = %s AND key = 'watermark';",
                        (self.name,),
                    )
                    row = cur.fetchone()
                if row is None:
                    return None
                return int(row[0])
        except Exception:
            return None

    def write_watermark(self, version: int) -> None:
        import psycopg

        with psycopg.connect(self._dsn) as conn:
            self._ensure_meta_table(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._meta_fqn} (sink_name, key, value)
                    VALUES (%s, 'watermark', %s)
                    ON CONFLICT (sink_name, key) DO UPDATE SET
                        value = EXCLUDED.value,
                        updated_at = now();
                    """,
                    (self.name, str(int(version))),
                )
            conn.commit()

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._dim = dim
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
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
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {self._table}_doc_id_idx ON {self._fqn} (doc_id);"
                )
                if self._index_lists:
                    op = self._DISTANCE_OPS[self._distance]
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {self._table}_embedding_idx
                        ON {self._fqn}
                        USING ivfflat (embedding {op})
                        WITH (lists = {int(self._index_lists)});
                        """
                    )
            register_vector(conn)

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()

        import psycopg
        from pgvector.psycopg import register_vector

        if self._dim is None:
            vector_col = "vector" if "vector" in rows.columns else "embedding"
            sample = rows[vector_col][0]
            self.ensure_schema(dim=len(sample))

        records = self._rows_to_records(rows)

        sql = f"""
            INSERT INTO {self._fqn}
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
        """

        with psycopg.connect(self._dsn) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.executemany(sql, records)
            conn.commit()

        return SinkWriteResult(n_upserted=len(records))

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: list[str]) -> SinkWriteResult:
        if not chunk_ids:
            return SinkWriteResult()
        import psycopg

        with psycopg.connect(self._dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._fqn} WHERE chunk_id = ANY(%s);",
                    (chunk_ids,),
                )
                deleted = cur.rowcount
            conn.commit()
        return SinkWriteResult(n_deleted=int(deleted or 0))

    # ------------------------------------------------------------------
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        import psycopg
        from pgvector.psycopg import register_vector

        op = self._DISTANCE_OPERATOR[self._distance]
        sql = f"""
            SELECT chunk_id, doc_id, text, embedding {op} %s AS score
            FROM {self._fqn}
            ORDER BY embedding {op} %s
            LIMIT %s;
        """
        with psycopg.connect(self._dsn) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(sql, (query_embedding, query_embedding, k))
                rows = cur.fetchall()

        return pl.DataFrame(
            {
                "chunk_id": [r[0] for r in rows],
                "doc_id": [r[1] for r in rows],
                "text": [r[2] for r in rows],
                "score": [float(r[3]) for r in rows],
            }
        )

    # ------------------------------------------------------------------
    def _rows_to_records(self, rows: pl.DataFrame) -> list[tuple[Any, ...]]:
        records: list[tuple[Any, ...]] = []
        for r in rows.iter_rows(named=True):
            meta = r.get("metadata") or "{}"
            if isinstance(meta, str):
                try:
                    meta_obj = json.loads(meta)
                except json.JSONDecodeError:
                    meta_obj = {"_raw": meta}
            else:
                meta_obj = meta
            records.append(
                (
                    r["chunk_id"],
                    r.get("doc_id"),
                    r.get("text"),
                    list(r.get("vector") or r.get("embedding") or []),
                    r.get("model"),
                    r.get("content_hash"),
                    r.get("embedded_at"),
                    json.dumps(meta_obj, default=str),
                )
            )
        return records
