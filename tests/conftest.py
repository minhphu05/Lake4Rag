# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Shared pytest fixtures.

Provides reusable Bronze / Silver / Gold sample DataFrames, a clean
local-disk Delta Lake URI, and a tiny multi-file corpus.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from lake4rag.utils.schemas import BRONZE_SCHEMA, GOLD_SCHEMA, SILVER_SCHEMA


@pytest.fixture
def tmp_lake_uri(tmp_path: Path) -> str:
    """A clean ``file://`` URI for a Delta Lake under ``tmp_path``."""
    return f"file://{tmp_path.as_posix()}"


@pytest.fixture
def tiny_corpus(tmp_path: Path) -> Path:
    """Two small text files of stable content."""
    root = tmp_path / "corpus"
    root.mkdir(parents=True, exist_ok=True)
    (root / "alpha.txt").write_text(
        "Lake4Rag is a high-performance, stateful RAG data pipeline framework.\n\n"
        "It treats your corpus as a versioned data product on a real lakehouse.\n" * 5,
        encoding="utf-8",
    )
    (root / "beta.md").write_text(
        "# Medallion Architecture\n\n"
        "Bronze, Silver, and Gold layers separate raw, cleaned, and enriched data.\n" * 5,
        encoding="utf-8",
    )
    return root


@pytest.fixture
def bronze_df() -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        {
            "doc_id": ["d-0", "d-1", "d-2"],
            "source_uri": ["mem://0", "mem://1", "mem://2"],
            "raw_text": [
                "First doc. " * 50,
                "Second doc with multiple paragraphs.\n\nSecond paragraph here.\n\nThird.",
                "Tiny doc.",
            ],
            "content_hash": ["a" * 64, "b" * 64, "c" * 64],
            "ingested_at": [now] * 3,
            "parser_name": ["test"] * 3,
            "metadata": ["{}"] * 3,
        },
        schema=BRONZE_SCHEMA,
    )


@pytest.fixture
def silver_df() -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        {
            "chunk_id": [f"d-1::{i:06d}" for i in range(5)],
            "doc_id": ["d-1"] * 5,
            "chunk_index": list(range(5)),
            "text": [f"chunk number {i} body" for i in range(5)],
            "token_count": [4] * 5,
            "char_count": [20] * 5,
            "content_hash": [f"hash{i:02d}" + "0" * 56 for i in range(5)],
            "source_doc_hash": ["src" + "0" * 61] * 5,
            "processed_at": [now] * 5,
            "processor_name": ["test"] * 5,
            "metadata": ["{}"] * 5,
        },
        schema=SILVER_SCHEMA,
    )


@pytest.fixture
def gold_df() -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        [
            {
                "chunk_id": f"g-{i}",
                "doc_id": "d-1",
                "text": f"chunk-{i}",
                "vector": [(i + 1) * 0.1] * 8,
                "vector_dim": 8,
                "model": "test",
                "content_hash": f"h-{i}",
                "embedded_at": now,
                "metadata": "{}",
            }
            for i in range(3)
        ],
        schema=GOLD_SCHEMA,
    )
