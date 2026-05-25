# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""RecursiveCharacterChunker tests."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.chunkers import RecursiveCharacterChunker
from lake4rag.utils.schemas import BRONZE_SCHEMA, SILVER_SCHEMA


def test_short_text_returns_one_chunk():
    chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk_text("hello world")
    assert chunks == ["hello world"]


def test_empty_text_returns_empty_list():
    assert RecursiveCharacterChunker().chunk_text("") == []
    assert RecursiveCharacterChunker().chunk_text("   ") == []


def test_long_text_is_split():
    text = "paragraph one is short.\n\n" + "x" * 600 + "\n\nparagraph three."
    chunker = RecursiveCharacterChunker(chunk_size=128, chunk_overlap=16)
    chunks = chunker.chunk_text(text)
    assert len(chunks) > 1


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        RecursiveCharacterChunker(chunk_size=10, chunk_overlap=10)


def test_chunk_dataframe_emits_silver_schema(bronze_df: pl.DataFrame):
    chunker = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=8)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert set(out.columns) == set(SILVER_SCHEMA)
    assert out.height >= bronze_df.height


def test_chunk_dataframe_handles_empty():
    empty = pl.DataFrame(schema=BRONZE_SCHEMA)
    out = RecursiveCharacterChunker().chunk_dataframe(empty)
    assert out.is_empty()
    assert set(out.columns) == set(SILVER_SCHEMA)


def test_chunk_id_is_deterministic(bronze_df: pl.DataFrame):
    chunker = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=0)
    a = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    b = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert a["chunk_id"].to_list() == b["chunk_id"].to_list()


def test_chunk_index_is_per_doc(bronze_df: pl.DataFrame):
    chunker = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=0)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    for _, group in out.group_by("doc_id"):
        idx = group.sort("chunk_index")["chunk_index"].to_list()
        assert idx[0] == 0
        assert idx == sorted(idx)


def test_source_doc_hash_carries_through(bronze_df: pl.DataFrame):
    chunker = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=0)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert "source_doc_hash" in out.columns
    for row in out.iter_rows(named=True):
        bronze_row = bronze_df.filter(pl.col("doc_id") == row["doc_id"]).row(0, named=True)
        assert row["source_doc_hash"] == bronze_row["content_hash"]


def test_custom_length_function():
    """length_function=callable must work for arbitrary token counters."""
    chunker = RecursiveCharacterChunker(
        chunk_size=5,
        chunk_overlap=1,
        length_function=lambda s: len(s.split()),
    )
    chunks = chunker.chunk_text("one two three four five six seven eight nine ten")
    assert len(chunks) > 1
