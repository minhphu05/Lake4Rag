# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""SentenceChunker tests (regex tokenizer is the dependency-free default)."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.chunkers import SentenceChunker
from lake4rag.utils.schemas import SILVER_SCHEMA


def test_packs_multiple_sentences_under_budget():
    chunker = SentenceChunker(chunk_size=200, chunk_overlap=0)
    text = " ".join(f"This is sentence number {i}." for i in range(5))
    chunks = chunker.chunk_text(text)
    assert len(chunks) >= 1
    # All sentence terminators preserved (none were split mid-sentence)
    for c in chunks:
        assert c.endswith(".") or c.endswith("?") or c.endswith("!")


def test_long_single_sentence_falls_back_to_hard_split():
    chunker = SentenceChunker(chunk_size=20, chunk_overlap=0)
    text = "x" * 100
    chunks = chunker.chunk_text(text)
    assert len(chunks) == 5
    assert all(len(c) <= 20 for c in chunks)


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        SentenceChunker(chunk_size=0)
    with pytest.raises(ValueError):
        SentenceChunker(chunk_overlap=-1)


def test_unknown_tokenizer_raises():
    with pytest.raises(ValueError, match="Unknown sent_tokenize"):
        SentenceChunker(sent_tokenize="invalid-name")


def test_custom_callable_tokenizer():
    chunker = SentenceChunker(
        chunk_size=20,
        chunk_overlap=0,
        sent_tokenize=lambda t: t.split("|"),
    )
    chunks = chunker.chunk_text("first|second|third|fourth")
    assert len(chunks) >= 1


def test_chunk_dataframe(bronze_df: pl.DataFrame):
    chunker = SentenceChunker(chunk_size=80, chunk_overlap=0)
    out = chunker.chunk_dataframe(bronze_df, text_col="raw_text", doc_id_col="doc_id")
    assert set(out.columns) == set(SILVER_SCHEMA)


def test_overlap_sentences():
    chunker = SentenceChunker(chunk_size=30, chunk_overlap=1)
    text = "Sentence one. Sentence two. Sentence three. Sentence four."
    chunks = chunker.chunk_text(text)
    assert len(chunks) >= 1
