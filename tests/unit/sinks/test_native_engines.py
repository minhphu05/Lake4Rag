# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Engine-level tests for the native search engines.

These exercise the low-level search engines directly (without the
``NativeLakeSink`` wrapper) so we can test correctness of every
metric / dim / persistence path in isolation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lake4rag.sinks._native import BruteForceEngine, build_filter_mask
from lake4rag.utils.schemas import GOLD_SCHEMA


def _gold(vectors: list[list[float]], **extra) -> pl.DataFrame:
    n = len(vectors)
    now = datetime.now(tz=timezone.utc)
    base = {
        "chunk_id": [f"c-{i}" for i in range(n)],
        "doc_id": ["d"] * n,
        "text": [f"text-{i}" for i in range(n)],
        "vector": vectors,
        "vector_dim": [len(vectors[0])] * n,
        "model": ["test"] * n,
        "content_hash": [f"h-{i}" for i in range(n)],
        "embedded_at": [now] * n,
        "metadata": ["{}"] * n,
    }
    base.update(extra)
    return pl.DataFrame(base, schema=GOLD_SCHEMA)


# ---------------------------------------------------------------------------
# BruteForceEngine -- correctness
# ---------------------------------------------------------------------------
class TestBruteForceCosine:
    def test_search_returns_unit_vectors(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(_gold([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]))
        idx, scores = engine.search([1.0, 0.0, 0.0, 0.0], k=1)
        assert idx == [0]
        assert pytest.approx(scores[0], abs=1e-6) == 1.0

    def test_top_k_ordering(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(
            _gold(
                [
                    [1.0, 0.0, 0.0],
                    [0.9, 0.1, 0.0],
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ]
            )
        )
        idx, scores = engine.search([1.0, 0.0, 0.0], k=3)
        assert idx[0] == 0
        assert idx[1] == 1
        assert scores[0] >= scores[1] >= scores[2]

    def test_k_larger_than_n_returns_all(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(_gold([[1.0, 0.0]] * 3))
        idx, _ = engine.search([1.0, 0.0], k=100)
        assert len(idx) == 3

    def test_zero_vectors_handled(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(_gold([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        idx, _ = engine.search([1.0, 0.0, 0.0], k=2)
        assert 1 in idx  # the non-zero one ranks higher

    def test_empty_index_returns_empty(self):
        engine = BruteForceEngine()
        engine.fit(pl.DataFrame(schema=GOLD_SCHEMA))
        idx, scores = engine.search([1.0, 0.0], k=5)
        assert idx == []
        assert scores == []

    def test_dim_mismatch_raises(self):
        engine = BruteForceEngine()
        engine.fit(_gold([[1.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match="dim"):
            engine.search([1.0, 0.0], k=1)

    def test_invalid_metric_raises(self):
        with pytest.raises(ValueError, match="metric"):
            BruteForceEngine(metric="not-a-metric")


class TestBruteForceIP:
    def test_inner_product_search(self):
        engine = BruteForceEngine(metric="ip")
        engine.fit(_gold([[2.0, 0.0], [1.0, 1.0], [0.0, 0.0]]))
        idx, scores = engine.search([1.0, 0.0], k=2)
        assert idx[0] == 0
        assert pytest.approx(scores[0]) == 2.0


class TestBruteForceL2:
    def test_l2_search(self):
        engine = BruteForceEngine(metric="l2")
        engine.fit(_gold([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]]))
        idx, scores = engine.search([0.0, 0.0], k=3)
        assert idx == [0, 1, 2]
        # Higher score == nearer (we negate L2 distance internally).
        assert scores[0] > scores[1] > scores[2]


class TestBruteForceFilter:
    def test_candidate_indices_restrict_results(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(_gold([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]))
        idx, _ = engine.search([1.0, 0.0], k=5, candidate_indices=[2])
        assert idx == [2]

    def test_empty_candidates_returns_nothing(self):
        engine = BruteForceEngine(metric="cosine")
        engine.fit(_gold([[1.0, 0.0]]))
        idx, _ = engine.search([1.0, 0.0], k=5, candidate_indices=[])
        assert idx == []


class TestBruteForcePersistence:
    def test_serialize_then_deserialize_roundtrip(self, tmp_path: Path):
        engine = BruteForceEngine(metric="cosine")
        gold = _gold([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        engine.fit(gold)
        path = tmp_path / "idx.npz"
        engine.serialize(str(path))
        assert path.exists()

        restored = BruteForceEngine.deserialize(str(path))
        assert restored.dim == 3
        assert restored.metric == "cosine"
        idx, _ = restored.search([1.0, 0.0, 0.0], k=1)
        assert idx == [0]


# ---------------------------------------------------------------------------
# build_filter_mask helper
# ---------------------------------------------------------------------------
class TestBuildFilterMask:
    def test_no_filter_returns_none(self):
        df = _gold([[1.0]] * 3)
        assert build_filter_mask(df, None) is None
        assert build_filter_mask(df, {}) is None

    def test_direct_column_match(self):
        df = _gold([[1.0]] * 3, doc_id=["a", "b", "a"])
        mask = build_filter_mask(df, {"doc_id": "a"})
        assert mask == [True, False, True]

    def test_metadata_json_match(self):
        df = _gold(
            [[1.0]] * 3,
            metadata=[
                '{"department": "HR"}',
                '{"department": "Eng"}',
                '{"department": "HR"}',
            ],
        )
        mask = build_filter_mask(df, {"department": "HR"})
        assert mask == [True, False, True]

    def test_combined_direct_and_metadata(self):
        df = _gold(
            [[1.0]] * 4,
            doc_id=["a", "a", "b", "b"],
            metadata=[
                '{"lang": "en"}',
                '{"lang": "vi"}',
                '{"lang": "en"}',
                '{"lang": "en"}',
            ],
        )
        mask = build_filter_mask(df, {"doc_id": "a", "lang": "en"})
        assert mask == [True, False, False, False]

    def test_invalid_metadata_json_treated_as_empty(self):
        df = _gold([[1.0]] * 2, metadata=["not-valid-json", '{"k": 1}'])
        mask = build_filter_mask(df, {"k": 1})
        assert mask == [False, True]


# ---------------------------------------------------------------------------
# HNSWEngine -- skipped if usearch isn't installed
# ---------------------------------------------------------------------------
usearch = pytest.importorskip("usearch")


class TestHNSWEngine:
    def setup_method(self):
        from lake4rag.sinks._native.hnsw import HNSWEngine

        self.HNSW = HNSWEngine

    def test_top_1_recall_on_orthogonal_vectors(self):
        engine = self.HNSW(metric="cosine", m=8, ef_construction=64, ef_search=64)
        n, dim = 100, 8
        vectors = []
        rng = np.random.default_rng(seed=42)
        for _ in range(n):
            v = rng.standard_normal(dim).tolist()
            vectors.append(v)
        gold = _gold(vectors)
        engine.fit(gold)

        # Query with the 17th vector itself; HNSW should return it as #1.
        idx, _ = engine.search(vectors[17], k=1)
        assert idx[0] == 17

    def test_empty_index_returns_empty(self):
        engine = self.HNSW(metric="cosine")
        engine.fit(pl.DataFrame(schema=GOLD_SCHEMA))
        idx, scores = engine.search([1.0, 0.0], k=5)
        assert idx == []
        assert scores == []

    def test_serialize_deserialize_roundtrip(self, tmp_path: Path):
        engine = self.HNSW(metric="cosine")
        rng = np.random.default_rng(seed=7)
        vectors = [rng.standard_normal(16).tolist() for _ in range(50)]
        engine.fit(_gold(vectors))
        path = tmp_path / "hnsw.usearch"
        engine.serialize(str(path))
        assert path.exists()

        restored = self.HNSW.deserialize(str(path), metric="cosine")
        idx, _ = restored.search(vectors[10], k=1)
        assert idx[0] == 10

    def test_dim_mismatch_raises(self):
        engine = self.HNSW(metric="cosine")
        engine.fit(_gold([[1.0, 0.0, 0.0, 0.0]] * 5))
        with pytest.raises(ValueError, match="dim"):
            engine.search([1.0, 0.0], k=1)
