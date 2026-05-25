# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""FixedSizeChunker tests."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.chunkers import FixedSizeChunker
from lake4rag.utils.schemas import SILVER_SCHEMA


def test_chunks_exact_size_no_overlap():
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=0)
    chunks = chunker.chunk_text("a" * 25)
    assert chunks == ["a" * 10, "a" * 10, "a" * 5]


def test_chunks_with_overlap():
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=4)
    chunks = chunker.chunk_text("0123456789ABCDEFGHIJ")
    assert chunks[0] == "0123456789"
    assert chunks[1] == "6789ABCDEF"


def test_short_text_one_chunk():
    chunker = FixedSizeChunker(chunk_size=512, chunk_overlap=0)
    assert chunker.chunk_text("tiny") == ["tiny"]


def test_empty_text_empty_list():
    assert FixedSizeChunker().chunk_text("") == []


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, chunk_overlap=20)


def test_chunk_dataframe_vectorized(bronze_df: pl.DataFrame):
    chunker = FixedSizeChunker(chunk_size=20, chunk_overlap=4)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert set(out.columns) == set(SILVER_SCHEMA)
    assert out.height >= bronze_df.height


def test_chunk_index_per_doc(bronze_df: pl.DataFrame):
    chunker = FixedSizeChunker(chunk_size=10, chunk_overlap=0)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    for _, group in out.group_by("doc_id"):
        idx = group.sort("chunk_index")["chunk_index"].to_list()
        assert idx[0] == 0
