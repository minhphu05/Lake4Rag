# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""InMemorySink tests."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl

from lake4rag.sinks import InMemorySink, SinkCapabilities
from lake4rag.utils.schemas import GOLD_SCHEMA


def _gold_row(chunk_id: str, vector: list[float]) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": "d1",
        "text": f"text-{chunk_id}",
        "vector": vector,
        "vector_dim": len(vector),
        "model": "test",
        "content_hash": "h",
        "embedded_at": datetime.now(tz=timezone.utc),
        "metadata": "{}",
    }


def _gold_df(rows):
    return pl.DataFrame(rows, schema=GOLD_SCHEMA)


def test_capabilities_returned():
    sink = InMemorySink()
    caps = sink.capabilities
    assert isinstance(caps, SinkCapabilities)
    assert caps.native_upsert
    assert caps.native_delete_by_filter


def test_upsert_and_delete():
    sink = InMemorySink()
    sink.ensure_schema(dim=4)

    res = sink.upsert(_gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0])]))
    assert res.n_upserted == 1
    assert len(sink) == 1

    res = sink.upsert(_gold_df([_gold_row("a", [0.0, 1.0, 0.0, 0.0])]))
    assert res.n_upserted == 1
    assert len(sink) == 1

    res = sink.delete(["a"])
    assert res.n_deleted == 1
    assert len(sink) == 0


def test_delete_by_filter_doc_id():
    sink = InMemorySink()
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
                _gold_row("b", [0.0, 1.0, 0.0, 0.0]),
                _gold_row("c", [0.0, 0.0, 1.0, 0.0]),
            ]
        )
    )
    res = sink.delete_by_filter({"doc_id": "d1"})
    assert res.n_deleted == 3


def test_search_returns_top_k_by_cosine():
    sink = InMemorySink()
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
                _gold_row("b", [0.0, 1.0, 0.0, 0.0]),
                _gold_row("c", [0.9, 0.1, 0.0, 0.0]),
            ]
        )
    )
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=2)
    assert hits.height == 2
    assert hits["chunk_id"][0] == "a"
    assert hits["score"][0] >= hits["score"][1]


def test_search_on_empty_returns_empty():
    sink = InMemorySink()
    hits = sink.search([1.0, 0.0], k=5)
    assert hits.is_empty()


def test_close_is_reentrant():
    sink = InMemorySink()
    sink.close()
    sink.close()


def test_context_manager():
    with InMemorySink() as sink:
        sink.ensure_schema(dim=4)
        sink.upsert(_gold_df([_gold_row("a", [0.5] * 4)]))
        assert len(sink) == 1


def test_health_check():
    sink = InMemorySink()
    assert sink.health_check() is True
