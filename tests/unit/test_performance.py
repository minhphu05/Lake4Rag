# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Performance smoke benchmarks.

These are not strict SLOs (CI runners vary wildly) -- they are
*regressions guards*: if the Polars-vectorized chunker suddenly takes
10x longer than the previous baseline, we want CI to fail loud.

Adjust the budgets here only when you understand why.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import polars as pl
import pytest

from lake4rag.chunkers import (
    FixedSizeChunker,
    RecursiveCharacterChunker,
    TokenChunker,
)
from lake4rag.embedder import MockEmbedder
from lake4rag.processors import PolarsProcessor
from lake4rag.utils.schemas import BRONZE_SCHEMA

pytestmark = pytest.mark.slow


def _bronze_corpus(n_docs: int = 1000, doc_chars: int = 1500) -> pl.DataFrame:
    body = "Lake4Rag chunking benchmark. " * (doc_chars // 30)
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        {
            "doc_id": [f"d-{i}" for i in range(n_docs)],
            "source_uri": [f"mem://{i}" for i in range(n_docs)],
            "raw_text": [body] * n_docs,
            "content_hash": [f"h{i:08d}" + "0" * 56 for i in range(n_docs)],
            "ingested_at": [now] * n_docs,
            "parser_name": ["bench"] * n_docs,
            "metadata": ["{}"] * n_docs,
        },
        schema=BRONZE_SCHEMA,
    )


def _bench(label: str, fn, *, budget_seconds: float):
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    print(f"\n[bench] {label}: {elapsed:.3f}s ({out.height:,} chunks)")
    assert elapsed < budget_seconds, (
        f"{label} took {elapsed:.2f}s, budget is {budget_seconds}s -- regression?"
    )
    return out


def test_fixed_size_chunker_throughput():
    bronze = _bronze_corpus(n_docs=500)
    chunker = FixedSizeChunker(chunk_size=512, chunk_overlap=64)
    _bench(
        "FixedSizeChunker on 500 docs",
        lambda: chunker.chunk_dataframe(bronze, text_col="raw_text", doc_id_col="doc_id"),
        budget_seconds=10.0,
    )


def test_recursive_chunker_throughput():
    bronze = _bronze_corpus(n_docs=200)
    chunker = RecursiveCharacterChunker(chunk_size=512, chunk_overlap=64)
    _bench(
        "RecursiveCharacterChunker on 200 docs",
        lambda: chunker.chunk_dataframe(bronze, text_col="raw_text", doc_id_col="doc_id"),
        budget_seconds=15.0,
    )


def test_processor_pipeline_throughput():
    bronze = _bronze_corpus(n_docs=300)
    processor = PolarsProcessor(chunk_size=256, chunk_overlap=32, strategy="fixed")
    _bench(
        "PolarsProcessor (fixed) on 300 docs",
        lambda: processor.process(bronze),
        budget_seconds=10.0,
    )


def test_mock_embedder_throughput():
    e = MockEmbedder(dim=128, batch_size=512)
    texts = ["benchmark text"] * 5_000
    t0 = time.perf_counter()
    vectors = e.embed_batch(texts)
    elapsed = time.perf_counter() - t0
    print(f"\n[bench] MockEmbedder 5,000 inputs (dim=128): {elapsed:.3f}s")
    assert len(vectors) == 5_000
    assert elapsed < 10.0


def test_token_chunker_falls_back_gracefully():
    """TokenChunker without tiktoken still finishes within budget."""
    bronze = _bronze_corpus(n_docs=200)
    chunker = TokenChunker(chunk_size=64, chunk_overlap=8)
    _bench(
        "TokenChunker on 200 docs (whitespace fallback)",
        lambda: chunker.chunk_dataframe(bronze, text_col="raw_text", doc_id_col="doc_id"),
        budget_seconds=15.0,
    )
