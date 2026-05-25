# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Tests for the lake4rag.testing helper module itself.

These verify that the conformance helpers correctly accept valid
implementations and reject non-conforming ones.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from lake4rag.chunkers import (
    BaseChunker,
    FixedSizeChunker,
    MarkdownHeaderChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    TokenChunker,
)
from lake4rag.embedder import MockEmbedder
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.parsers.base import BaseParser
from lake4rag.sinks import InMemorySink
from lake4rag.sinks.base import BaseSink, SinkWriteResult
from lake4rag.testing import (
    assert_valid_chunker,
    assert_valid_embedder,
    assert_valid_parser,
    assert_valid_sink,
)


# -- Parser ------------------------------------------------------------------
def test_assert_valid_parser_accepts_simple_text(tmp_path: Path):
    assert_valid_parser(SimpleTextParser(), tmp_path=tmp_path)


def test_assert_valid_parser_rejects_non_subclass():
    class NotAParser:
        def parse(self, p):
            return pl.DataFrame()

    with pytest.raises(AssertionError):
        assert_valid_parser(NotAParser())  # type: ignore[arg-type]


def test_assert_valid_parser_rejects_wrong_schema(tmp_path: Path):
    class BadParser(BaseParser):
        name = "bad"

        def parse(self, file_path: str) -> pl.DataFrame:
            return pl.DataFrame({"wrong": ["nope"]})

    with pytest.raises(Exception):
        assert_valid_parser(BadParser(), tmp_path=tmp_path)


# -- Chunker -----------------------------------------------------------------
@pytest.mark.parametrize(
    "chunker",
    [
        FixedSizeChunker(chunk_size=64, chunk_overlap=8),
        RecursiveCharacterChunker(chunk_size=64, chunk_overlap=8),
        TokenChunker(chunk_size=20, chunk_overlap=2),
        SentenceChunker(chunk_size=80, chunk_overlap=0),
        MarkdownHeaderChunker(max_depth=3),
    ],
    ids=["fixed", "recursive", "token", "sentence", "markdown_header"],
)
def test_assert_valid_chunker_accepts_every_builtin(chunker: BaseChunker):
    assert_valid_chunker(chunker)


def test_assert_valid_chunker_rejects_non_subclass():
    class NotAChunker:
        def chunk_text(self, t):
            return [t]

    with pytest.raises(AssertionError):
        assert_valid_chunker(NotAChunker())  # type: ignore[arg-type]


def test_assert_valid_chunker_rejects_non_deterministic():
    import random

    class FlakyChunker(BaseChunker):
        name = "flaky"

        def chunk_text(self, text: str) -> list[str]:
            return [f"{random.random()}-{text[:8]}"]

    with pytest.raises(AssertionError):
        assert_valid_chunker(FlakyChunker())


# -- Embedder ----------------------------------------------------------------
def test_assert_valid_embedder_accepts_mock():
    assert_valid_embedder(MockEmbedder(dim=8))


def test_assert_valid_embedder_rejects_wrong_count():
    class BadEmbedder(BaseEmbedder):
        name = "bad"
        dim = 4
        max_retries = 1

        def embed_batch(self, texts):
            return [[0.0] * self.dim]  # wrong: returns 1 vector regardless of input count

    with pytest.raises(AssertionError):
        assert_valid_embedder(BadEmbedder())


def test_assert_valid_embedder_rejects_wrong_dim():
    class BadDimEmbedder(BaseEmbedder):
        name = "bad-dim"
        dim = 8
        max_retries = 1

        def embed_batch(self, texts):
            return [[0.0] * 7 for _ in texts]  # wrong dim

    with pytest.raises(AssertionError):
        assert_valid_embedder(BadDimEmbedder())


# -- Sink --------------------------------------------------------------------
def test_assert_valid_sink_accepts_inmemory():
    assert_valid_sink(InMemorySink())


def test_assert_valid_sink_rejects_non_subclass():
    class NotASink:
        def upsert(self, df):
            pass

    with pytest.raises(AssertionError):
        assert_valid_sink(NotASink())  # type: ignore[arg-type]


def test_assert_valid_sink_rejects_non_idempotent_upsert():
    class CountingSink(BaseSink):
        name = "counting"

        def __init__(self):
            self._n = 0

        def ensure_schema(self, *, dim: int) -> None:
            pass

        def upsert(self, rows):
            self._n += rows.height
            return SinkWriteResult(n_upserted=self._n)  # wrong: cumulative

        def delete(self, ids):
            return SinkWriteResult(n_deleted=len(list(ids)))

    with pytest.raises(AssertionError):
        assert_valid_sink(CountingSink())
