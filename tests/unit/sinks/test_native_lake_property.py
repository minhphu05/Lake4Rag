# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Property-based / fuzz tests for the brute-force engine.

Goal: prove that for any reasonable input, the engine's top-k matches
the cosine-similarity ordering computed naïvely with NumPy. This is
the "ground truth" reference for the BruteForceEngine, and (with
slack) for the HNSW engine too.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import polars as pl
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st

from lake4rag.sinks._native import BruteForceEngine
from lake4rag.utils.schemas import GOLD_SCHEMA

# Bounded float strategy so we don't trigger NaN / inf paths.
_floats = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)


def _gold_from_arr(arr: np.ndarray) -> pl.DataFrame:
    n, _dim = arr.shape
    now = datetime.now(tz=timezone.utc)
    rows = [
        {
            "chunk_id": f"c{i}",
            "doc_id": "d",
            "text": "",
            "vector": arr[i].tolist(),
            "vector_dim": int(arr.shape[1]),
            "model": "test",
            "content_hash": f"h{i}",
            "embedded_at": now,
            "metadata": "{}",
        }
        for i in range(n)
    ]
    return pl.DataFrame(rows, schema=GOLD_SCHEMA)


def _ground_truth_topk(matrix: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    """Reference cosine-similarity top-k computed in plain NumPy."""
    norm_m = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm_m[norm_m == 0] = 1.0
    nm = matrix / norm_m
    nq = query / (np.linalg.norm(query) or 1.0)
    scores = nm @ nq
    return np.argsort(-scores)[:k].tolist()


@given(
    n=st.integers(min_value=2, max_value=80),
    dim=st.integers(min_value=2, max_value=16),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=20, deadline=None)
def test_brute_force_top1_matches_ground_truth(n: int, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, dim)).astype(np.float32)
    query = rng.standard_normal(dim).astype(np.float32)

    engine = BruteForceEngine(metric="cosine")
    engine.fit(_gold_from_arr(matrix))
    idx, _ = engine.search(query.tolist(), k=1)

    expected = _ground_truth_topk(matrix, query, 1)
    assert idx[:1] == expected[:1]


@given(
    n=st.integers(min_value=10, max_value=100),
    dim=st.integers(min_value=4, max_value=24),
    k=st.integers(min_value=2, max_value=10),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=20, deadline=None)
def test_brute_force_topk_set_matches_ground_truth(n: int, dim: int, k: int, seed: int):
    """The *set* of top-k IDs must match exactly (ordering may swap on
    near-ties due to float rounding, so we compare the set)."""
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, dim)).astype(np.float32)
    query = rng.standard_normal(dim).astype(np.float32)

    engine = BruteForceEngine(metric="cosine")
    engine.fit(_gold_from_arr(matrix))
    idx, _ = engine.search(query.tolist(), k=k)

    expected = _ground_truth_topk(matrix, query, k)
    assert set(idx) == set(expected)


@given(
    n=st.integers(min_value=5, max_value=40),
    dim=st.integers(min_value=4, max_value=12),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=15, deadline=None)
def test_self_query_returns_self_as_top_match(n: int, dim: int, seed: int):
    """Querying with a vector that's in the index must return that
    vector as the #1 match."""
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, dim)).astype(np.float32)

    engine = BruteForceEngine(metric="cosine")
    engine.fit(_gold_from_arr(matrix))

    target = rng.integers(0, n)
    idx, _ = engine.search(matrix[target].tolist(), k=1)
    assert idx[0] == target


@given(
    n=st.integers(min_value=3, max_value=30),
    dim=st.integers(min_value=4, max_value=10),
)
@settings(max_examples=10, deadline=None)
def test_brute_force_scores_are_in_descending_order(n: int, dim: int):
    rng = np.random.default_rng(seed=hash((n, dim)) % 2**32)
    matrix = rng.standard_normal((n, dim)).astype(np.float32)
    query = rng.standard_normal(dim).astype(np.float32)

    engine = BruteForceEngine(metric="cosine")
    engine.fit(_gold_from_arr(matrix))
    _idx, scores = engine.search(query.tolist(), k=n)

    assert scores == sorted(scores, reverse=True)
