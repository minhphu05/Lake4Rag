# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Performance regression guards for NativeLakeSink.

These are not strict SLOs (CI hardware varies wildly). They are
loud-failing thresholds we expect to hold on any reasonable runner.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import polars as pl
import pytest

from lake4rag.sinks import NativeLakeSink
from lake4rag.utils.schemas import GOLD_SCHEMA

pytestmark = pytest.mark.slow


def _gold(vectors: np.ndarray) -> pl.DataFrame:
    n, _ = vectors.shape
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        [
            {
                "chunk_id": f"c{i}",
                "doc_id": "d",
                "text": "",
                "vector": vectors[i].tolist(),
                "vector_dim": int(vectors.shape[1]),
                "model": "test",
                "content_hash": f"h{i}",
                "embedded_at": now,
                "metadata": "{}",
            }
            for i in range(n)
        ],
        schema=GOLD_SCHEMA,
    )


def _bench(label: str, fn, *, budget_seconds: float):
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    print(f"\n[bench] {label}: {elapsed:.3f}s")
    assert elapsed < budget_seconds, f"{label} took {elapsed:.2f}s, budget {budget_seconds}s"
    return out


def test_brute_force_50k_query_under_budget():
    rng = np.random.default_rng(seed=2026)
    n, dim = 50_000, 256
    vectors = rng.standard_normal((n, dim)).astype(np.float32)

    sink = NativeLakeSink(engine="brute_force", metric="cosine")
    sink.ensure_schema(dim=dim)

    # Build (one-time): 50k×256 vectors should fit and L2-normalise quickly.
    _bench(
        "BruteForce build 50k×256",
        lambda: sink.upsert(_gold(vectors)) or sink.search(vectors[0].tolist(), k=10),
        budget_seconds=15.0,
    )

    # Steady-state query latency (cache warm).
    queries = [vectors[i].tolist() for i in range(0, 100, 10)]
    t0 = time.perf_counter()
    for q in queries:
        sink.search(q, k=10)
    avg_ms = (time.perf_counter() - t0) / len(queries) * 1000
    print(f"\n[bench] BruteForce avg query 50k×256: {avg_ms:.2f} ms")
    # Generous budget so the test stays green on slow runners (Windows VM,
    # ARM emulation, no AVX-512). Production hardware should land 10-50x faster.
    assert avg_ms < 1500.0, f"avg query latency {avg_ms:.2f} ms exceeded 1500 ms budget"


def test_brute_force_filter_doesnt_blow_up():
    """Filter should be O(N) in mask construction + O(M) in scan where M
    is filtered count. Should not be drastically slower than no-filter."""
    rng = np.random.default_rng(seed=7)
    n, dim = 5_000, 64
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    df = _gold(vectors).with_columns(
        pl.Series("metadata", [f'{{"bucket": {i % 10}}}' for i in range(n)])
    )

    sink = NativeLakeSink(engine="brute_force")
    sink.ensure_schema(dim=dim)
    sink.upsert(df)

    t0 = time.perf_counter()
    for _ in range(20):
        sink.search(vectors[0].tolist(), k=10, filter={"bucket": 3})
    elapsed = time.perf_counter() - t0
    print(f"\n[bench] 20 filtered queries on 5k×64: {elapsed:.3f}s")
    assert elapsed < 10.0
