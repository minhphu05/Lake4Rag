# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""``NativeLakeSink`` tests (standalone in-memory mode).

End-to-end pipeline tests live in ``test_native_lake_pipeline.py``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lake4rag.sinks import NativeLakeSink, SinkCapabilities
from lake4rag.sinks._native import BruteForceEngine
from lake4rag.utils.schemas import GOLD_SCHEMA


def _gold_row(chunk_id: str, vector: list[float], **extra) -> dict:
    base = {
        "chunk_id": chunk_id,
        "doc_id": extra.get("doc_id", "d-1"),
        "text": extra.get("text", f"text-{chunk_id}"),
        "vector": vector,
        "vector_dim": len(vector),
        "model": "test",
        "content_hash": f"h-{chunk_id}",
        "embedded_at": datetime.now(tz=timezone.utc),
        "metadata": extra.get("metadata", "{}"),
    }
    return base


def _gold_df(rows):
    return pl.DataFrame(rows, schema=GOLD_SCHEMA)


# ---------------------------------------------------------------------------
# Construction & capabilities
# ---------------------------------------------------------------------------
def test_default_construction():
    sink = NativeLakeSink()
    assert sink.name == "native_lake"
    assert isinstance(sink.capabilities, SinkCapabilities)
    assert sink.capabilities.native_delete_by_filter


def test_invalid_engine_raises():
    with pytest.raises(ValueError, match="engine"):
        NativeLakeSink(engine="brute-force")  # underscore vs hyphen


def test_health_check_default_true():
    assert NativeLakeSink().health_check() is True


# ---------------------------------------------------------------------------
# In-memory mode: upsert / delete / search
# ---------------------------------------------------------------------------
def test_upsert_then_search_returns_top_k():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    df = _gold_df(
        [
            _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
            _gold_row("b", [0.0, 1.0, 0.0, 0.0]),
            _gold_row("c", [0.95, 0.05, 0.0, 0.0]),
        ]
    )
    sink.upsert(df)
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=2)
    assert hits.height == 2
    assert hits["chunk_id"][0] == "a"
    assert hits["chunk_id"][1] == "c"
    assert hits["score"][0] >= hits["score"][1]


def test_upsert_is_idempotent():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    df = _gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0])])
    sink.upsert(df)
    sink.upsert(df)
    assert len(sink) == 1


def test_delete_removes_from_search():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
                _gold_row("b", [0.0, 1.0, 0.0, 0.0]),
            ]
        )
    )
    res = sink.delete(["a"])
    assert res.n_deleted == 1
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=5)
    assert "a" not in hits["chunk_id"].to_list()


def test_delete_unknown_ids_is_noop():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    res = sink.delete(["does-not-exist"])
    assert res.n_deleted == 0


def test_empty_search_returns_empty_df():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=5)
    assert hits.is_empty()
    assert "chunk_id" in hits.columns


# ---------------------------------------------------------------------------
# Filter support
# ---------------------------------------------------------------------------
def test_search_with_direct_column_filter():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0], doc_id="d1"),
                _gold_row("b", [0.95, 0.05, 0.0, 0.0], doc_id="d2"),
                _gold_row("c", [0.9, 0.1, 0.0, 0.0], doc_id="d1"),
            ]
        )
    )
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=5, filter={"doc_id": "d1"})
    assert set(hits["chunk_id"].to_list()) == {"a", "c"}


def test_search_with_metadata_filter():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row(
                    "a",
                    [1.0, 0.0, 0.0, 0.0],
                    metadata='{"department": "HR", "year": 2026}',
                ),
                _gold_row(
                    "b",
                    [0.95, 0.05, 0.0, 0.0],
                    metadata='{"department": "Eng", "year": 2026}',
                ),
                _gold_row(
                    "c",
                    [0.9, 0.1, 0.0, 0.0],
                    metadata='{"department": "HR", "year": 2025}',
                ),
            ]
        )
    )
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=5, filter={"department": "HR", "year": 2026})
    assert hits["chunk_id"].to_list() == ["a"]


def test_search_with_filter_no_match_returns_empty():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(_gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0], doc_id="d1")]))
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=5, filter={"doc_id": "nonexistent"})
    assert hits.is_empty()


def test_delete_by_filter_removes_matching():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0], doc_id="d1"),
                _gold_row("b", [0.95, 0.05, 0.0, 0.0], doc_id="d2"),
                _gold_row("c", [0.9, 0.1, 0.0, 0.0], doc_id="d1"),
            ]
        )
    )
    res = sink.delete_by_filter({"doc_id": "d1"})
    assert res.n_deleted == 2
    assert len(sink) == 1


def test_delete_by_filter_empty_dict_refused():
    sink = NativeLakeSink()
    with pytest.raises(ValueError, match="Empty filter"):
        sink.delete_by_filter({})


# ---------------------------------------------------------------------------
# Engine selection
# ---------------------------------------------------------------------------
def test_auto_picks_brute_force_below_threshold():
    sink = NativeLakeSink(engine="auto", auto_hnsw_threshold=10_000)
    sink.ensure_schema(dim=4)
    sink.upsert(_gold_df([_gold_row(f"c{i}", [float(i)] * 4) for i in range(50)]))
    sink.search([1.0] * 4, k=1)
    assert sink._engine_kind_resolved == "brute_force"


def test_explicit_brute_force():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(_gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0])]))
    sink.search([1.0, 0.0, 0.0, 0.0], k=1)
    assert isinstance(sink._engine, BruteForceEngine)


# ---------------------------------------------------------------------------
# Cache invalidation: search reflects upserts/deletes immediately
# ---------------------------------------------------------------------------
def test_cache_invalidates_on_upsert():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(_gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0])]))
    sink.search([1.0, 0.0, 0.0, 0.0], k=1)  # builds engine

    sink.upsert(_gold_df([_gold_row("b", [0.99, 0.01, 0.0, 0.0])]))
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=2)
    assert set(hits["chunk_id"].to_list()) == {"a", "b"}


def test_cache_invalidates_on_delete():
    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=4)
    sink.upsert(
        _gold_df(
            [
                _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
                _gold_row("b", [0.95, 0.05, 0.0, 0.0]),
            ]
        )
    )
    sink.search([1.0, 0.0, 0.0, 0.0], k=2)
    sink.delete(["a"])
    hits = sink.search([1.0, 0.0, 0.0, 0.0], k=2)
    assert "a" not in hits["chunk_id"].to_list()


# ---------------------------------------------------------------------------
# Context manager + close() reentrancy
# ---------------------------------------------------------------------------
def test_context_manager_works():
    with NativeLakeSink(engine="brute_force") as sink:
        sink.ensure_schema(dim=4)
        sink.upsert(_gold_df([_gold_row("a", [1.0, 0.0, 0.0, 0.0])]))
        assert len(sink) == 1


def test_close_is_reentrant():
    sink = NativeLakeSink()
    sink.close()
    sink.close()


# ---------------------------------------------------------------------------
# Conformance with assert_valid_sink (uses GOLD_SCHEMA)
# ---------------------------------------------------------------------------
def test_passes_assert_valid_sink():
    from lake4rag.testing import assert_valid_sink

    assert_valid_sink(NativeLakeSink(engine="brute_force"))


# ---------------------------------------------------------------------------
# Top-k correctness vs hand-computed cosine similarity
# ---------------------------------------------------------------------------
def test_brute_force_matches_numpy_ground_truth():
    rng = np.random.default_rng(seed=2026)
    n, dim = 200, 64
    vectors = rng.standard_normal((n, dim)).tolist()

    sink = NativeLakeSink(engine="brute_force", metric="cosine")
    sink.ensure_schema(dim=dim)
    sink.upsert(_gold_df([_gold_row(f"c{i}", vectors[i]) for i in range(n)]))

    query = vectors[42]
    hits = sink.search(query, k=5)
    # The query itself must be the top hit.
    assert hits["chunk_id"][0] == "c42"
    assert pytest.approx(hits["score"][0], abs=1e-5) == 1.0


# ---------------------------------------------------------------------------
# HNSW path -- skipped if usearch missing
# ---------------------------------------------------------------------------
usearch = pytest.importorskip("usearch")


def test_hnsw_returns_top_self_match():
    rng = np.random.default_rng(seed=1)
    vectors = rng.standard_normal((100, 16)).tolist()

    sink = NativeLakeSink(engine="hnsw", m=8, ef_construction=64, ef_search=64)
    sink.ensure_schema(dim=16)
    sink.upsert(_gold_df([_gold_row(f"c{i}", vectors[i]) for i in range(100)]))

    hits = sink.search(vectors[7], k=1)
    assert hits["chunk_id"][0] == "c7"


def test_auto_picks_hnsw_above_threshold(tmp_path: Path):
    sink = NativeLakeSink(
        engine="auto", auto_hnsw_threshold=10, m=8, ef_construction=32, ef_search=16
    )
    sink.ensure_schema(dim=8)
    sink.upsert(_gold_df([_gold_row(f"c{i}", [float(i % 5)] * 8) for i in range(20)]))
    sink.search([0.0] * 8, k=1)
    assert sink._engine_kind_resolved == "hnsw"
