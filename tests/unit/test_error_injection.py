# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Error injection tests.

These probe the framework's behaviour under the typical production
failure modes: bad inputs, broken parsers, transient API errors,
sink down, etc. Goal: nothing silently swallows data; every error
either retries or surfaces clearly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag import RAGPipeline
from lake4rag.embedder import MockEmbedder
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.parsers.base import BaseParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink, SinkRunner
from lake4rag.sinks.base import (
    BaseSink,
    SinkWriteResult,
    TransientSinkError,
)
from lake4rag.testing import sample_gold_df


# ---------------------------------------------------------------------------
# Bad parser: one file blows up, the rest of the batch keeps going.
# ---------------------------------------------------------------------------
class FlakyParser(BaseParser):
    name = "flaky"

    def parse(self, file_path: str) -> pl.DataFrame:
        if "boom" in file_path:
            raise RuntimeError("simulated parse failure")
        text = Path(file_path).read_text(encoding="utf-8")
        return pl.DataFrame(
            {
                "doc_id": [str(Path(file_path).resolve())],
                "raw_text": [text],
                "metadata": [self._encode_meta({"parser": self.name})],
            },
            schema=self.OUTPUT_SCHEMA,
        )


def test_per_file_parser_failure_isolates(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "good.txt").write_text("Good doc content.\n", encoding="utf-8")
    (src / "boom.txt").write_text("This will explode.\n", encoding="utf-8")

    sink = InMemorySink()
    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(FlakyParser())
        .with_processor(PolarsProcessor(chunk_size=64, chunk_overlap=0))
        .with_embedder(MockEmbedder(dim=8))
        .with_sink(sink)
    )
    report = pipe.run_incremental_sync(source=str(src))
    # 1 good doc made it through; the boom file is captured as an error.
    assert report.bronze_upserts == 1
    assert any("boom" in e for e in report.errors)


# ---------------------------------------------------------------------------
# Embedder retries on transient errors.
# ---------------------------------------------------------------------------
def test_embedder_recovers_from_transient(tmp_path: Path):
    calls = {"n": 0}

    class FlakyEmbedder(BaseEmbedder):
        name = "flaky-emb"
        dim = 8
        model = "flaky"
        batch_size = 16
        max_retries = 4
        backoff_initial = 0.0
        backoff_max = 0.0
        RETRYABLE_EXCEPTIONS = (ConnectionError,)

        def embed_batch(self, texts):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("simulated 503")
            return [[0.0] * self.dim for _ in texts]

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "n.txt").write_text("hello content here. " * 10, encoding="utf-8")

    sink = InMemorySink()
    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=32, chunk_overlap=0))
        .with_embedder(FlakyEmbedder())
        .with_sink(sink)
    )
    report = pipe.run_incremental_sync(source=str(notes))
    assert report.embedded_chunks > 0
    assert calls["n"] >= 3, "embedder must have been retried"


# ---------------------------------------------------------------------------
# Embedder permanent error stops the run loud.
# ---------------------------------------------------------------------------
def test_embedder_fatal_error_propagates(tmp_path: Path):
    class FatalEmbedder(BaseEmbedder):
        name = "fatal"
        dim = 8
        model = "fatal"
        max_retries = 1
        RETRYABLE_EXCEPTIONS = (ConnectionError,)

        def embed_batch(self, texts):
            raise PermissionError("auth failure")

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "n.txt").write_text("abc " * 10, encoding="utf-8")

    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=32, chunk_overlap=0))
        .with_embedder(FatalEmbedder())
        .with_sink(InMemorySink())
    )
    with pytest.raises(PermissionError):
        pipe.run_incremental_sync(source=str(notes))


# ---------------------------------------------------------------------------
# SinkRunner retries on TransientSinkError, gives up after max_retries.
# ---------------------------------------------------------------------------
class FlakySink(BaseSink):
    name = "flaky-sink"

    def __init__(self, *, fail_first: int = 2):
        self._dim = None
        self._fail_first = fail_first
        self._calls = 0

    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim

    def upsert(self, rows):
        self._calls += 1
        if self._calls <= self._fail_first:
            raise TransientSinkError("simulated rate limit")
        return SinkWriteResult(n_upserted=rows.height)

    def delete(self, ids: Sequence[str]):
        return SinkWriteResult(n_deleted=len(list(ids)))


def test_sinkrunner_retries_then_succeeds():
    sink = FlakySink(fail_first=2)
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=5, backoff_base=0.0)

    df = sample_gold_df(n=3, dim=8).with_columns(pl.lit("INSERT").alias("_op"))
    stats = runner.apply_cdf(df)
    assert stats.rows_written == 3


def test_sinkrunner_gives_up_after_max_retries():
    sink = FlakySink(fail_first=99)
    sink.ensure_schema(dim=8)
    runner = SinkRunner(sink, max_retries=2, backoff_base=0.0)

    df = sample_gold_df(n=2, dim=8).with_columns(pl.lit("INSERT").alias("_op"))
    with pytest.raises(TransientSinkError):
        runner.apply_cdf(df)


# ---------------------------------------------------------------------------
# Schema mismatch surfaces clearly.
# ---------------------------------------------------------------------------
def test_schema_mismatch_raises_clear_error(tmp_path: Path):

    class WrongShapeParser(BaseParser):
        name = "wrong-shape"

        def parse(self, file_path: str) -> pl.DataFrame:
            return pl.DataFrame({"completely": ["wrong"]})

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "n.txt").write_text("abc", encoding="utf-8")

    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(WrongShapeParser())
        .with_processor(PolarsProcessor(chunk_size=32, chunk_overlap=0))
        .with_embedder(MockEmbedder(dim=8))
        .with_sink(InMemorySink())
    )
    # The wrong-shape DataFrame fails when we try to add Bronze metadata cols
    # (e.g. content_hash on missing raw_text). Either way: not silent.
    with pytest.raises(Exception):
        pipe.run_incremental_sync(source=str(notes))
