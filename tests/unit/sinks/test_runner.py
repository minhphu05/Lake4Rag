# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""SinkRunner tests."""

from __future__ import annotations

import polars as pl
import pytest

from lake4rag.sinks import (
    InMemorySink,
    SinkRunner,
    chunked,
)
from lake4rag.testing import sample_gold_df


def test_runner_routes_inserts_to_upsert():
    sink = InMemorySink()
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=0, backoff_base=0.0)

    df = sample_gold_df(n=3, dim=8).with_columns(pl.lit("INSERT").alias("_op"))
    stats = runner.apply_cdf(df)
    assert stats.rows_written == 3
    assert stats.rows_deleted == 0


def test_runner_routes_deletes_to_delete():
    sink = InMemorySink()
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=0, backoff_base=0.0)

    df = sample_gold_df(n=3, dim=8).with_columns(pl.lit("INSERT").alias("_op"))
    runner.apply_cdf(df)

    delete_df = sample_gold_df(n=3, dim=8).with_columns(pl.lit("DELETE").alias("_op"))
    stats = runner.apply_cdf(delete_df)
    assert stats.rows_deleted == 3


def test_runner_handles_mixed_batch():
    sink = InMemorySink()
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=0, backoff_base=0.0)

    df1 = sample_gold_df(n=3, dim=8).with_columns(pl.lit("INSERT").alias("_op"))
    runner.apply_cdf(df1)

    df = pl.concat(
        [
            sample_gold_df(n=2, dim=8).with_columns(pl.lit("UPDATE").alias("_op")),
            sample_gold_df(n=1, dim=8).with_columns(pl.lit("DELETE").alias("_op")),
        ]
    )
    stats = runner.apply_cdf(df)
    assert stats.rows_written == 2
    assert stats.rows_deleted == 1


def test_runner_lowercase_op_supported():
    sink = InMemorySink()
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=0, backoff_base=0.0)
    df = sample_gold_df(n=2, dim=8).with_columns(pl.lit("insert").alias("_op"))
    stats = runner.apply_cdf(df)
    assert stats.rows_written == 2


def test_runner_empty_dataframe_is_noop():
    sink = InMemorySink()
    runner = SinkRunner(sink, max_retries=0, backoff_base=0.0)
    df = pl.DataFrame(schema={"_op": pl.Utf8, "chunk_id": pl.Utf8})
    stats = runner.apply_cdf(df)
    assert stats.rows_in == 0


def test_runner_requires_op_column():
    sink = InMemorySink()
    runner = SinkRunner(sink)
    df = sample_gold_df(n=1, dim=8)  # no _op column
    with pytest.raises(ValueError, match="_op"):
        runner.apply_cdf(df)


def test_chunked_yields_correct_slices():
    df = pl.DataFrame({"a": list(range(10))})
    slices = list(chunked(df, 3))
    assert len(slices) == 4
    assert [s.height for s in slices] == [3, 3, 3, 1]
