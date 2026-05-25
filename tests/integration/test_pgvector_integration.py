# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Integration tests for PgVectorSink against the docker-compose stack.

Run with::

    docker compose -f tests/docker/docker-compose.yml up -d
    pytest -m integration tests/integration/test_pgvector_integration.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import polars as pl
import pytest

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")
pgvector = pytest.importorskip("pgvector")

from lake4rag.sinks import PgVectorSink
from lake4rag.utils.schemas import GOLD_SCHEMA


def _dsn() -> str:
    return os.environ.get("PG_TEST_DSN", "postgresql://lake4rag:lake4rag@localhost:5432/lake4rag")


def _gold_row(chunk_id: str, dim: int = 4) -> dict:
    base = [0.1, 0.2, 0.3, 0.4]
    return {
        "chunk_id": chunk_id,
        "doc_id": "d1",
        "text": f"text-{chunk_id}",
        "embedding": (base * ((dim // len(base)) + 1))[:dim],
        "embedding_dim": dim,
        "model": "test",
        "content_hash": "h",
        "embedded_at": datetime.now(tz=timezone.utc),
        "metadata": "{}",
    }


def test_pgvector_upsert_search_delete():
    sink = PgVectorSink(
        connection_string=_dsn(),
        table="lake4rag_it",
        index_lists=None,  # tiny dataset; skip ANN index
    )
    sink.ensure_schema(dim=4)

    df = pl.DataFrame([_gold_row(f"c{i}") for i in range(3)], schema=GOLD_SCHEMA)
    res = sink.upsert(df)
    assert res.n_upserted == 3

    hits = sink.search([0.1, 0.2, 0.3, 0.4], k=2)
    assert hits.height == 2

    res = sink.delete(["c0", "c1", "c2"])
    assert res.n_deleted == 3
