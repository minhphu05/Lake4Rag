# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Embedder tests."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import pytest

from lake4rag.embedder import HashEmbedder, MockEmbedder, get_embedder, register_embedder
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.batching import pack_batches
from lake4rag.embedder.cost import CostTracker
from lake4rag.utils.schemas import GOLD_SCHEMA, SILVER_SCHEMA


def _silver(*texts: str) -> pl.DataFrame:
    n = len(texts)
    return pl.DataFrame(
        {
            "chunk_id": [f"c::{i:06d}" for i in range(n)],
            "doc_id": ["d"] * n,
            "chunk_index": list(range(n)),
            "text": list(texts),
            "token_count": [len(t.split()) for t in texts],
            "char_count": [len(t) for t in texts],
            "content_hash": [f"h{i}" for i in range(n)],
            "source_doc_hash": ["src"] * n,
            "processed_at": [datetime.now(tz=timezone.utc)] * n,
            "processor_name": ["test"] * n,
            "metadata": ["{}"] * n,
        },
        schema=SILVER_SCHEMA,
    )


def test_mock_embedder_is_deterministic():
    e = MockEmbedder(dim=16)
    assert e.embed_batch(["hello"]) == e.embed_batch(["hello"])


def test_hash_embedder_alias_points_to_mock():
    assert HashEmbedder is MockEmbedder


def test_mock_embedder_dimension_enforced():
    with pytest.raises(ValueError):
        MockEmbedder(dim=2)
    with pytest.raises(ValueError):
        MockEmbedder(dim=99999)


def test_mock_embedder_returns_unit_vector():
    e = MockEmbedder(dim=32)
    [v] = e.embed_batch(["hello"])
    norm = sum(x * x for x in v) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_embedder_emits_gold_schema_with_vector_column():
    e = MockEmbedder(dim=16, batch_size=2)
    silver = _silver("a", "b", "c", "d", "e")
    gold = e.embed(silver)
    assert set(gold.columns) == set(GOLD_SCHEMA)
    assert gold.height == 5
    assert len(gold["vector"][0]) == 16
    assert int(gold["vector_dim"][0]) == 16
    assert "embedding" not in gold.columns


def test_embedder_handles_empty_silver():
    e = MockEmbedder(dim=8)
    out = e.embed(pl.DataFrame(schema=SILVER_SCHEMA))
    assert out.is_empty()
    assert set(out.columns) == set(GOLD_SCHEMA)


def test_async_embed_matches_sync():
    import asyncio

    e = MockEmbedder(dim=8)
    silver = _silver("a", "b", "c")
    sync_gold = e.embed(silver)
    async_gold = asyncio.run(e.embed_async(silver))
    assert sync_gold["vector"].to_list() == async_gold["vector"].to_list()


def test_embed_dataframe_adds_vector_column():
    e = MockEmbedder(dim=8)
    df = pl.DataFrame({"text": ["a", "b", "c"]})
    out = e.embed_dataframe(df)
    assert "vector" in out.columns
    assert all(len(v) == 8 for v in out["vector"].to_list())


def test_cost_tracker_accumulates():
    e = MockEmbedder(dim=8)
    e.PRICE_PER_1M_TOKENS_USD = 1.0  # force cost recording
    before = e.cost.total_requests
    e.embed_batch(["alpha", "beta"])
    assert e.cost.total_requests == before + 1
    assert e.cost.total_tokens > 0


def test_pack_batches_respects_input_cap():
    batches = pack_batches(["a"] * 100, max_inputs=10, max_tokens=10_000)
    assert all(len(b) <= 10 for b in batches)


def test_pack_batches_respects_token_budget():
    batches = pack_batches(
        ["one two three"] * 100,
        max_inputs=10_000,
        max_tokens=6,
        length_fn=lambda t: len(t.split()),
    )
    for b in batches[:-1]:
        total = sum(len(t.split()) for t in b)
        assert total <= 6


def test_embedder_retry_then_success():
    calls = {"n": 0}

    class FlakyEmbedder(BaseEmbedder):
        name = "flaky"
        dim = 4
        model = "flaky-1"
        batch_size = 8
        max_retries = 5
        backoff_initial = 0.0
        backoff_max = 0.0
        RETRYABLE_EXCEPTIONS = (ConnectionError,)

        def embed_batch(self, texts):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("simulated flake")
            return [[0.0] * self.dim for _ in texts]

    silver = _silver("a", "b")
    gold = FlakyEmbedder().embed(silver)
    assert calls["n"] == 3
    assert gold.height == 2


def test_embedder_does_not_swallow_permanent_errors():
    class BrokenEmbedder(BaseEmbedder):
        name = "broken"
        dim = 4
        model = "broken-1"
        max_retries = 2
        backoff_initial = 0.0
        backoff_max = 0.0
        RETRYABLE_EXCEPTIONS = (ConnectionError,)

        def embed_batch(self, texts):
            raise ValueError("permanent!")

    with pytest.raises(ValueError, match="permanent"):
        BrokenEmbedder().embed(_silver("a"))


def test_registry_resolves_short_names():
    e = get_embedder("mock", dim=8)
    assert isinstance(e, MockEmbedder)


def test_registry_dotted_path_works():
    e = get_embedder("lake4rag.embedder.mock.MockEmbedder", dim=8)
    assert isinstance(e, MockEmbedder)


def test_registry_unknown_raises():
    with pytest.raises(KeyError):
        get_embedder("not-a-real-embedder")


def test_register_embedder_decorator():
    @register_embedder("temp_test_embedder")
    class TempEmbedder(BaseEmbedder):
        name = "temp_test"
        dim = 4

        def embed_batch(self, texts):
            return [[0.0] * self.dim for _ in texts]

    e = get_embedder("temp_test_embedder")
    assert isinstance(e, TempEmbedder)


def test_cost_tracker_per_model_tracking():
    tracker = CostTracker()
    tracker.record(model="model-a", tokens=1000, price_per_1m_tokens_usd=1.0)
    tracker.record(model="model-a", tokens=500, price_per_1m_tokens_usd=1.0)
    tracker.record(model="model-b", tokens=2000, price_per_1m_tokens_usd=2.0)

    assert tracker.total_tokens == 3500
    assert tracker.total_requests == 3
    assert abs(tracker.total_cost_usd - (1500 / 1_000_000 + 2000 * 2 / 1_000_000)) < 1e-9
    assert tracker.per_model["model-a"]["tokens"] == 1500
    assert tracker.per_model["model-b"]["requests"] == 1


def test_cost_tracker_reset():
    tracker = CostTracker()
    tracker.record(model="m", tokens=100, price_per_1m_tokens_usd=1.0)
    tracker.reset()
    assert tracker.total_tokens == 0
    assert tracker.per_model == {}
