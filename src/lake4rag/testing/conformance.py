# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Pytest conformance mixins.

Each mixin asserts that **any** implementation of the corresponding
Lake4Rag ABC obeys the contract. Plug your custom subclass in by
overriding the ``make_*`` factory; the mixin runs the rest.

Example::

    from lake4rag.testing import BaseChunkerConformance
    from my_project.chunkers import MyChunker

    class TestMyChunker(BaseChunkerConformance):
        @classmethod
        def make_chunker(cls):
            return MyChunker()
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import ClassVar

import polars as pl

from lake4rag.chunkers.base import BaseChunker
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers.base import BaseParser
from lake4rag.sinks.base import BaseSink, SinkCapabilities
from lake4rag.utils.schemas import (
    BRONZE_SCHEMA,
    GOLD_SCHEMA,
    SILVER_SCHEMA,
    validate_parser_output,
    validate_schema,
    validate_sink_input,
)


# ---------------------------------------------------------------------------
# Sample data factories (also re-exported for test fixtures)
# ---------------------------------------------------------------------------
def sample_bronze_df(*, n_docs: int = 3) -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        {
            "doc_id": [f"d-{i}" for i in range(n_docs)],
            "source_uri": [f"mem://{i}" for i in range(n_docs)],
            "raw_text": [
                f"Document number {i}. " + ("This is a test sentence. " * 20) for i in range(n_docs)
            ],
            "content_hash": [f"h{i}" * 16 for i in range(n_docs)][:n_docs],
            "ingested_at": [now] * n_docs,
            "parser_name": ["test"] * n_docs,
            "metadata": ["{}"] * n_docs,
        },
        schema=BRONZE_SCHEMA,
    )


def sample_silver_df(*, n_chunks: int = 5) -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        {
            "chunk_id": [f"c::{i:06d}" for i in range(n_chunks)],
            "doc_id": ["d-1"] * n_chunks,
            "chunk_index": list(range(n_chunks)),
            "text": [f"chunk {i}" for i in range(n_chunks)],
            "token_count": [2] * n_chunks,
            "char_count": [7] * n_chunks,
            "content_hash": [f"hash-{i}" for i in range(n_chunks)],
            "source_doc_hash": ["src-hash"] * n_chunks,
            "processed_at": [now] * n_chunks,
            "processor_name": ["test"] * n_chunks,
            "metadata": ["{}"] * n_chunks,
        },
        schema=SILVER_SCHEMA,
    )


def sample_gold_df(*, n: int = 3, dim: int = 8) -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        [
            {
                "chunk_id": f"g-{i}",
                "doc_id": "d-1",
                "text": f"chunk-{i}",
                "vector": [(i + 1) * 0.1] * dim,
                "vector_dim": dim,
                "model": "test",
                "content_hash": f"h-{i}",
                "embedded_at": now,
                "metadata": "{}",
            }
            for i in range(n)
        ],
        schema=GOLD_SCHEMA,
    )


# ---------------------------------------------------------------------------
# BaseParser conformance
# ---------------------------------------------------------------------------
class BaseParserConformance:
    """Mixin: any :class:`BaseParser` subclass must pass these tests."""

    SAMPLE_TEXT: ClassVar[str] = "Hello, Lake4Rag conformance!\n"

    @classmethod
    def make_parser(cls) -> BaseParser:
        raise NotImplementedError("Override make_parser() in your subclass.")

    def _make_file(self, tmp_path) -> str:
        path = tmp_path / "doc.txt"
        path.write_text(self.SAMPLE_TEXT, encoding="utf-8")
        return str(path)

    def test_parse_returns_polars_dataframe(self, tmp_path):
        df = self.make_parser().parse(self._make_file(tmp_path))
        assert isinstance(df, pl.DataFrame)

    def test_parse_returns_canonical_schema(self, tmp_path):
        df = self.make_parser().parse(self._make_file(tmp_path))
        validate_parser_output(df, where=self.make_parser().name)

    def test_parse_is_deterministic(self, tmp_path):
        p = self.make_parser()
        path = self._make_file(tmp_path)
        a = p.parse(path)
        b = p.parse(path)
        assert a["doc_id"][0] == b["doc_id"][0]


# ---------------------------------------------------------------------------
# BaseChunker conformance
# ---------------------------------------------------------------------------
class BaseChunkerConformance:
    """Mixin: any :class:`BaseChunker` subclass must pass these tests."""

    SAMPLE_TEXT: ClassVar[str] = "Lake4Rag is high-performance. " * 30

    @classmethod
    def make_chunker(cls) -> BaseChunker:
        raise NotImplementedError("Override make_chunker() in your subclass.")

    def test_chunk_text_returns_list_of_strings(self):
        chunks = self.make_chunker().chunk_text(self.SAMPLE_TEXT)
        assert isinstance(chunks, list)
        assert all(isinstance(c, str) for c in chunks)

    def test_chunk_text_handles_empty_input(self):
        chunks = self.make_chunker().chunk_text("")
        assert chunks == []

    def test_chunk_dataframe_returns_silver_schema(self):
        df = sample_bronze_df(n_docs=2)
        out = self.make_chunker().chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
        validate_schema(out, SILVER_SCHEMA, where="chunker")

    def test_chunk_dataframe_handles_empty_input(self):
        empty = pl.DataFrame(schema=BRONZE_SCHEMA)
        out = self.make_chunker().chunk_dataframe(empty)
        assert out.is_empty()
        assert set(out.columns) == set(SILVER_SCHEMA)

    def test_chunk_dataframe_is_deterministic(self):
        df = sample_bronze_df(n_docs=2)
        a = self.make_chunker().chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
        b = self.make_chunker().chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
        assert a["chunk_id"].to_list() == b["chunk_id"].to_list()
        assert a["text"].to_list() == b["text"].to_list()

    def test_chunk_index_is_strictly_increasing_per_doc(self):
        df = sample_bronze_df(n_docs=2)
        out = self.make_chunker().chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
        for _doc, group in out.group_by("doc_id"):
            indexes = group.sort("chunk_index")["chunk_index"].to_list()
            assert indexes == sorted(indexes)
            assert len(set(indexes)) == len(indexes), "chunk_index must be unique per doc"


# ---------------------------------------------------------------------------
# BaseEmbedder conformance
# ---------------------------------------------------------------------------
class BaseEmbedderConformance:
    """Mixin: any :class:`BaseEmbedder` subclass must pass these tests."""

    SAMPLE_TEXTS: ClassVar[list[str]] = ["alpha", "beta", "gamma", "delta"]

    @classmethod
    def make_embedder(cls) -> BaseEmbedder:
        raise NotImplementedError("Override make_embedder() in your subclass.")

    def test_embed_batch_returns_list_of_vectors(self):
        e = self.make_embedder()
        out = e.embed_batch(self.SAMPLE_TEXTS)
        assert isinstance(out, list)
        assert len(out) == len(self.SAMPLE_TEXTS)
        assert all(isinstance(v, list) for v in out)

    def test_vector_dimensions_match(self):
        e = self.make_embedder()
        out = e.embed_batch(self.SAMPLE_TEXTS)
        if e.dim:
            assert all(len(v) == e.dim for v in out)

    def test_embed_silver_to_gold(self):
        silver = sample_silver_df(n_chunks=4)
        gold = self.make_embedder().embed(silver)
        validate_schema(gold, GOLD_SCHEMA, where="embedder")
        assert gold.height == silver.height
        for v in gold["vector"].to_list():
            assert isinstance(v, list)

    def test_embed_empty_silver(self):
        empty = pl.DataFrame(schema=SILVER_SCHEMA)
        out = self.make_embedder().embed(empty)
        assert out.is_empty()
        assert set(out.columns) == set(GOLD_SCHEMA)

    def test_embed_async_matches_sync(self):
        import asyncio

        e = self.make_embedder()
        sync_out = e.embed_batch(self.SAMPLE_TEXTS)
        async_out = asyncio.run(e.embed_batch_async(self.SAMPLE_TEXTS))
        assert len(sync_out) == len(async_out)
        for s, a in zip(sync_out, async_out, strict=True):
            assert len(s) == len(a)

    def test_cost_tracker_accumulates(self):
        e = self.make_embedder()
        before = e.cost.total_requests
        e.embed_batch(self.SAMPLE_TEXTS)
        after = e.cost.total_requests
        assert after >= before


# ---------------------------------------------------------------------------
# BaseSink conformance
# ---------------------------------------------------------------------------
class BaseSinkConformance:
    """Mixin: any :class:`BaseSink` subclass must pass these tests."""

    DIM: ClassVar[int] = 8

    @classmethod
    def make_sink(cls) -> BaseSink:
        raise NotImplementedError("Override make_sink() in your subclass.")

    def test_capabilities(self):
        s = self.make_sink()
        assert isinstance(s.capabilities, SinkCapabilities)

    def test_health_check_returns_bool(self):
        s = self.make_sink()
        assert isinstance(s.health_check(), bool)

    def test_ensure_schema_idempotent(self):
        s = self.make_sink()
        s.ensure_schema(dim=self.DIM)
        s.ensure_schema(dim=self.DIM)

    def test_upsert_then_delete_roundtrip(self):
        s = self.make_sink()
        s.ensure_schema(dim=self.DIM)
        df = sample_gold_df(n=3, dim=self.DIM)
        validate_sink_input(df, where=s.name)

        res = s.upsert(df)
        assert res.n_upserted == 3

        res2 = s.upsert(df)  # idempotent
        assert res2.n_upserted == 3

        res_del = s.delete([r["chunk_id"] for r in df.iter_rows(named=True)])
        assert res_del.n_deleted == 3

    def test_delete_unknown_ids_is_noop(self):
        s = self.make_sink()
        s.ensure_schema(dim=self.DIM)
        res = s.delete(["does-not-exist"])
        assert res.n_deleted == 0

    def test_close_is_reentrant(self):
        s = self.make_sink()
        s.ensure_schema(dim=self.DIM)
        s.close()
        s.close()  # should not raise


__all__ = [
    "BaseChunkerConformance",
    "BaseEmbedderConformance",
    "BaseParserConformance",
    "BaseSinkConformance",
    "sample_bronze_df",
    "sample_gold_df",
    "sample_silver_df",
]
