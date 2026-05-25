# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""TokenChunker tests (whitespace fallback when tiktoken absent)."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.chunkers import TokenChunker
from lake4rag.utils.schemas import SILVER_SCHEMA


def test_short_text_one_chunk():
    chunker = TokenChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk_text("hello world")
    assert chunks == ["hello world"]


def test_long_text_split_words():
    chunker = TokenChunker(chunk_size=5, chunk_overlap=1)
    text = " ".join(["word"] * 20)
    chunks = chunker.chunk_text(text)
    assert len(chunks) > 1


def test_invalid_overlap():
    with pytest.raises(ValueError):
        TokenChunker(chunk_size=10, chunk_overlap=10)


def test_chunk_dataframe(bronze_df: pl.DataFrame):
    chunker = TokenChunker(chunk_size=8, chunk_overlap=2)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert set(out.columns) == set(SILVER_SCHEMA)
    assert out.height >= bronze_df.height
