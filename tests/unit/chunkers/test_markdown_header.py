# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""MarkdownHeaderChunker tests."""

from __future__ import annotations

import json

import polars as pl
import pytest

from lake4rag.chunkers import MarkdownHeaderChunker
from lake4rag.utils.schemas import SILVER_SCHEMA

SAMPLE_MD = """# Title

Top-level intro.

## Section A

Body of A.

### Subsection A.1

Body of A.1.

## Section B

Body of B.
"""


def test_splits_at_headers():
    chunker = MarkdownHeaderChunker(max_depth=3)
    chunks = chunker.chunk_text(SAMPLE_MD)
    assert len(chunks) == 4  # # Title, ## Section A, ### Subsection A.1, ## Section B


def test_attaches_header_path_metadata():
    chunker = MarkdownHeaderChunker(max_depth=3)
    pieces = chunker._split_with_paths(SAMPLE_MD)
    paths = [p for _, p in pieces]
    assert ["Title"] in paths
    assert ["Title", "Section A"] in paths
    assert ["Title", "Section A", "Subsection A.1"] in paths


def test_max_depth_caps_split():
    chunker = MarkdownHeaderChunker(max_depth=2)
    chunks = chunker.chunk_text(SAMPLE_MD)
    # Subsection A.1 should be merged with Section A now
    assert len(chunks) == 3


def test_invalid_depth():
    with pytest.raises(ValueError):
        MarkdownHeaderChunker(max_depth=0)
    with pytest.raises(ValueError):
        MarkdownHeaderChunker(max_depth=10)


def test_chunk_dataframe_attaches_header_path_in_metadata(bronze_df: pl.DataFrame):
    chunker = MarkdownHeaderChunker(max_depth=3)
    df = bronze_df.with_columns(pl.lit(SAMPLE_MD).alias("raw_text"))
    out = chunker.chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
    assert set(out.columns) == set(SILVER_SCHEMA)
    metadatas = [json.loads(m) for m in out["metadata"].to_list()]
    assert all("header_path" in m for m in metadatas)


def test_no_headers_yields_one_chunk():
    chunker = MarkdownHeaderChunker(max_depth=3)
    text = "Just a plain paragraph with no headers at all."
    chunks = chunker.chunk_text(text)
    assert len(chunks) == 1
