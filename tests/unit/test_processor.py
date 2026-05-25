# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""PolarsProcessor tests."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import pytest

from lake4rag.chunkers import (
    RecursiveCharacterChunker,
)
from lake4rag.processors import PolarsProcessor
from lake4rag.utils.schemas import BRONZE_SCHEMA, SILVER_SCHEMA


def _bronze_row(doc_id: str, text: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "doc_id": [doc_id],
            "source_uri": [f"file:///{doc_id}"],
            "raw_text": [text],
            "content_hash": ["a" * 64],
            "ingested_at": [datetime.now(tz=timezone.utc)],
            "parser_name": ["test"],
            "metadata": ["{}"],
        },
        schema=BRONZE_SCHEMA,
    )


def test_processor_emits_silver_schema():
    bronze = _bronze_row("d1", "Hello world. " * 100)
    silver = PolarsProcessor(chunk_size=64, chunk_overlap=8).process(bronze)
    assert set(silver.columns) == set(SILVER_SCHEMA)
    assert silver.height > 1
    assert all(silver["chunk_id"].str.starts_with("d1::").to_list())


def test_processor_handles_empty_input():
    empty = pl.DataFrame(schema=BRONZE_SCHEMA)
    out = PolarsProcessor().process(empty)
    assert out.is_empty()
    assert set(out.columns) == set(SILVER_SCHEMA)


def test_processor_short_doc_one_chunk():
    bronze = _bronze_row("d1", "tiny")
    silver = PolarsProcessor(chunk_size=512, chunk_overlap=0).process(bronze)
    assert silver.height == 1
    assert silver["text"][0].strip() == "tiny"


def test_processor_normalizes_whitespace():
    text = "hello   world\n\n\n\nbye"
    bronze = _bronze_row("d1", text)
    silver = PolarsProcessor(chunk_size=512, chunk_overlap=0).process(bronze)
    assert "   " not in silver["text"][0]


def test_processor_chunk_index_strictly_increasing():
    bronze = _bronze_row("d1", "x" * 5000)
    silver = PolarsProcessor(chunk_size=128, chunk_overlap=0).process(bronze)
    indexes = silver["chunk_index"].to_list()
    assert indexes == sorted(indexes)


@pytest.mark.parametrize(
    "strategy",
    ["recursive", "fixed", "fixed_size", "token", "sentence", "markdown_header"],
)
def test_processor_supports_every_strategy(strategy: str):
    bronze = _bronze_row("d1", "Sentence one. " * 30)
    out = PolarsProcessor(chunk_size=64, chunk_overlap=0, strategy=strategy).process(bronze)
    assert set(out.columns) == set(SILVER_SCHEMA)
    assert out.height >= 1


def test_processor_accepts_custom_chunker():
    bronze = _bronze_row("d1", "abc " * 100)
    chunker = RecursiveCharacterChunker(chunk_size=32, chunk_overlap=4)
    out = PolarsProcessor(chunker=chunker).process(bronze)
    assert out.height > 1


def test_processor_accepts_dotted_path_strategy():
    bronze = _bronze_row("d1", "abc " * 100)
    out = PolarsProcessor(
        strategy="lake4rag.chunkers.fixed_size.FixedSizeChunker",
        chunk_size=32,
        chunk_overlap=0,
    ).process(bronze)
    assert out.height > 1


def test_processor_source_doc_hash_carries_through():
    bronze = _bronze_row("d1", "abc " * 100)
    out = PolarsProcessor(chunk_size=32, chunk_overlap=0).process(bronze)
    assert all(h == "a" * 64 for h in out["source_doc_hash"].to_list())


def test_processor_can_disable_normalization():
    bronze = _bronze_row("d1", "hello   world")
    out = PolarsProcessor(chunk_size=512, chunk_overlap=0, normalize_whitespace=False).process(
        bronze
    )
    assert "   " in out["text"][0]
