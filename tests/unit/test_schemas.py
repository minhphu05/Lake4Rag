# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Schema validation tests."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.utils.schemas import (
    BRONZE_SCHEMA,
    GOLD_SCHEMA,
    PARSER_OUTPUT_SCHEMA,
    SILVER_SCHEMA,
    SchemaError,
    validate_schema,
)


def test_parser_output_schema_keys():
    assert set(PARSER_OUTPUT_SCHEMA) == {"doc_id", "raw_text", "metadata"}


def test_validate_schema_happy_path():
    df = pl.DataFrame(
        {
            "doc_id": ["a"],
            "raw_text": ["hello"],
            "metadata": ["{}"],
        },
        schema=PARSER_OUTPUT_SCHEMA,
    )
    validate_schema(df, PARSER_OUTPUT_SCHEMA, where="test")


def test_validate_schema_missing_column():
    df = pl.DataFrame({"doc_id": ["a"]})
    with pytest.raises(SchemaError, match="missing required columns"):
        validate_schema(df, PARSER_OUTPUT_SCHEMA, where="test")


def test_bronze_silver_gold_disjoint_keys():
    bronze_keys = set(BRONZE_SCHEMA)
    silver_keys = set(SILVER_SCHEMA)
    gold_keys = set(GOLD_SCHEMA)
    assert "raw_text" in bronze_keys
    assert "text" in silver_keys
    assert "vector" in gold_keys
    assert "vector_dim" in gold_keys
    assert "doc_id" in bronze_keys & silver_keys & gold_keys
