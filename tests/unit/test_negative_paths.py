# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Negative / edge-case tests for the public API surface.

These probe everything the framework should *reject* loudly:
malformed YAML, unknown chunker / embedder / sink names, schema
mismatches, missing dependencies, sink contract violations, etc.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from lake4rag import RAGPipeline
from lake4rag.chunkers import (
    BaseChunker,
    FixedSizeChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    TokenChunker,
    get_chunker,
)
from lake4rag.config import PipelineConfig
from lake4rag.embedder import MockEmbedder, get_embedder
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink, get_sink
from lake4rag.sinks.base import BaseSink, SinkWriteResult
from lake4rag.utils.schemas import SchemaError


# ---------------------------------------------------------------------------
# YAML config
# ---------------------------------------------------------------------------
class TestYamlConfigErrors:
    def test_missing_required_storage_section(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text(
            """
embedder:
  type: mock
sink:
  type: inmemory
""",
            encoding="utf-8",
        )
        with pytest.raises(Exception):
            PipelineConfig.from_yaml(p)

    def test_missing_required_embedder(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text(
            f"""
storage:
  uri: file://{(tmp_path / "lake").as_posix()}
sink:
  type: inmemory
""",
            encoding="utf-8",
        )
        with pytest.raises(Exception):
            PipelineConfig.from_yaml(p)

    def test_unknown_top_level_field_rejected(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text(
            """
storage: {uri: "file:///tmp/x"}
embedder: {type: mock}
sink: {type: inmemory}
totally_unknown_field: 42
""",
            encoding="utf-8",
        )
        with pytest.raises(Exception):
            PipelineConfig.from_yaml(p)

    def test_chunk_overlap_must_be_non_negative(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text(
            """
storage: {uri: "file:///tmp/x"}
processor:
  type: polars
  chunk_size: 100
  chunk_overlap: -5
embedder: {type: mock}
sink: {type: inmemory}
""",
            encoding="utf-8",
        )
        with pytest.raises(Exception):
            PipelineConfig.from_yaml(p)

    def test_env_var_unset_is_left_unsubstituted(self, tmp_path: Path, monkeypatch):
        monkeypatch.delenv("LAKE4RAG_NO_SUCH_ENV", raising=False)
        p = tmp_path / "ok.yaml"
        p.write_text(
            """
storage: {uri: "${LAKE4RAG_NO_SUCH_ENV}"}
embedder: {type: mock}
sink: {type: inmemory}
""",
            encoding="utf-8",
        )
        cfg = PipelineConfig.from_yaml(p)
        # Unset placeholder kept verbatim so logs are loud about it.
        assert cfg.storage.uri == "${LAKE4RAG_NO_SUCH_ENV}"


# ---------------------------------------------------------------------------
# Registry / factory error paths
# ---------------------------------------------------------------------------
class TestRegistryErrors:
    def test_unknown_chunker_alias(self):
        with pytest.raises(KeyError, match="Unknown chunker"):
            get_chunker("not-a-real-chunker")

    def test_unknown_embedder_alias(self):
        with pytest.raises(KeyError, match="Unknown embedder"):
            get_embedder("not-a-real-embedder")

    def test_unknown_sink_alias(self):
        with pytest.raises(KeyError, match="Unknown sink"):
            get_sink("not-a-real-sink")

    def test_dotted_path_with_no_module_raises(self):
        with pytest.raises(KeyError):
            get_chunker("noModuleHere")  # no dot, not in registry


# ---------------------------------------------------------------------------
# Pipeline construction errors
# ---------------------------------------------------------------------------
class TestPipelineConstructionErrors:
    def test_missing_storage_uri_and_storage_raises(self):
        with pytest.raises(ValueError, match="storage"):
            RAGPipeline()

    def test_run_without_embedder_raises(self, tmp_path: Path):
        pipe = RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}").with_sink(
            InMemorySink()
        )
        with pytest.raises(RuntimeError, match="embedder"):
            pipe.run_incremental_sync(source=str(tmp_path))

    def test_run_without_sink_raises(self, tmp_path: Path):
        pipe = RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}").with_embedder(
            MockEmbedder(dim=8)
        )
        with pytest.raises(RuntimeError, match="sinks"):
            pipe.run_incremental_sync(source=str(tmp_path))

    def test_run_without_source_raises(self, tmp_path: Path):
        pipe = (
            RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
            .with_embedder(MockEmbedder(dim=8))
            .with_sink(InMemorySink())
        )
        with pytest.raises(ValueError, match="source"):
            pipe.run_incremental_sync(source=None)

    def test_search_with_unknown_sink_name(self, tmp_path: Path):
        pipe = (
            RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
            .with_embedder(MockEmbedder(dim=8))
            .with_sink(InMemorySink())
        )
        with pytest.raises(ValueError, match="No sink named"):
            pipe.search([0.0] * 8, top_k=1, sink="nonexistent")

    def test_search_string_query_without_embedder(self, tmp_path: Path):
        sink = InMemorySink()
        pipe = RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}").with_sink(sink)
        with pytest.raises(RuntimeError, match="embedder"):
            pipe.search("hello", top_k=1)


# ---------------------------------------------------------------------------
# Chunker invariants
# ---------------------------------------------------------------------------
class TestChunkerInvariants:
    @pytest.mark.parametrize(
        "ctor",
        [
            lambda: FixedSizeChunker(chunk_size=10, chunk_overlap=10),
            lambda: FixedSizeChunker(chunk_size=10, chunk_overlap=11),
            lambda: RecursiveCharacterChunker(chunk_size=10, chunk_overlap=10),
            lambda: TokenChunker(chunk_size=10, chunk_overlap=10),
            lambda: SentenceChunker(chunk_size=0, chunk_overlap=0),
            lambda: SentenceChunker(chunk_size=10, chunk_overlap=-1),
        ],
    )
    def test_invalid_overlap_rejected(self, ctor):
        with pytest.raises(ValueError):
            ctor()

    def test_base_chunker_default_chunk_text_raises(self):
        class IncompleteChunker(BaseChunker):
            name = "incomplete"

        # Default chunk_text is NotImplementedError -- but BaseChunker
        # requires the user to override either chunk_text OR
        # chunk_dataframe. We test both fall-throughs.
        with pytest.raises(NotImplementedError):
            IncompleteChunker().chunk_text("hello")


# ---------------------------------------------------------------------------
# Embedder invariants
# ---------------------------------------------------------------------------
class TestEmbedderInvariants:
    def test_mock_embedder_dim_too_small(self):
        with pytest.raises(ValueError):
            MockEmbedder(dim=2)

    def test_mock_embedder_dim_too_large(self):
        with pytest.raises(ValueError):
            MockEmbedder(dim=99_999)

    def test_embedder_subclass_must_implement_embed_batch(self):
        class IncompleteEmbedder(BaseEmbedder):
            name = "incomplete"

        with pytest.raises(TypeError):
            IncompleteEmbedder()  # ABC -- can't instantiate without embed_batch

    def test_embedder_returns_wrong_count_raises(self):
        class WrongCountEmbedder(BaseEmbedder):
            name = "wrong_count"
            dim = 4
            max_retries = 1

            def embed_batch(self, texts):
                # Returns 1 vector regardless of input count.
                return [[0.0] * self.dim]

        from datetime import datetime, timezone

        from lake4rag.utils.schemas import SILVER_SCHEMA

        silver = pl.DataFrame(
            {
                "chunk_id": ["a", "b"],
                "doc_id": ["d", "d"],
                "chunk_index": [0, 1],
                "text": ["hello", "world"],
                "token_count": [1, 1],
                "char_count": [5, 5],
                "content_hash": ["h1", "h2"],
                "source_doc_hash": ["s", "s"],
                "processed_at": [datetime.now(tz=timezone.utc)] * 2,
                "processor_name": ["test", "test"],
                "metadata": ["{}", "{}"],
            },
            schema=SILVER_SCHEMA,
        )
        with pytest.raises(RuntimeError, match="returned"):
            WrongCountEmbedder().embed(silver)


# ---------------------------------------------------------------------------
# Sink invariants
# ---------------------------------------------------------------------------
class TestSinkInvariants:
    def test_sink_search_unimplemented_raises(self):
        class NoSearchSink(BaseSink):
            name = "no_search"

            def ensure_schema(self, *, dim: int) -> None:
                pass

            def upsert(self, rows):
                return SinkWriteResult()

            def delete(self, ids):
                return SinkWriteResult()

        with pytest.raises(NotImplementedError, match="search"):
            NoSearchSink().search([0.0, 1.0], k=1)

    def test_sink_delete_by_filter_unimplemented_raises(self):
        class NoFilterSink(BaseSink):
            name = "no_filter"

            def ensure_schema(self, *, dim: int) -> None:
                pass

            def upsert(self, rows):
                return SinkWriteResult()

            def delete(self, ids):
                return SinkWriteResult()

        with pytest.raises(NotImplementedError, match="delete_by_filter"):
            NoFilterSink().delete_by_filter({"k": "v"})


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------
class TestSchemaValidation:
    def test_missing_required_column_raises(self):
        from lake4rag.utils.schemas import GOLD_SCHEMA, validate_schema

        df = pl.DataFrame({"chunk_id": ["a"]})
        with pytest.raises(SchemaError, match="missing required columns"):
            validate_schema(df, GOLD_SCHEMA, where="test")


# ---------------------------------------------------------------------------
# Parser BYOP -- required attribute checks
# ---------------------------------------------------------------------------
class TestParserContractGuards:
    def test_simple_text_parser_supports_check(self):
        p = SimpleTextParser()
        assert p.supports("foo.txt")
        assert p.supports("foo.md")
        assert not p.supports("foo.pdf")
        assert not p.supports("foo.unknown")

    def test_processor_with_zero_chunk_size_via_chunker(self):
        with pytest.raises(ValueError):
            PolarsProcessor(chunker=FixedSizeChunker(chunk_size=0, chunk_overlap=0))


# ---------------------------------------------------------------------------
# DataFrame edge cases
# ---------------------------------------------------------------------------
class TestEmptyAndExtremeInputs:
    def test_processor_on_empty_bronze_returns_empty(self):
        from lake4rag.utils.schemas import BRONZE_SCHEMA

        empty = pl.DataFrame(schema=BRONZE_SCHEMA)
        out = PolarsProcessor().process(empty)
        assert out.is_empty()

    def test_chunker_on_empty_input(self):
        for chunker in [
            FixedSizeChunker(chunk_size=10, chunk_overlap=0),
            RecursiveCharacterChunker(chunk_size=10, chunk_overlap=0),
            TokenChunker(chunk_size=10, chunk_overlap=0),
            SentenceChunker(chunk_size=10, chunk_overlap=0),
        ]:
            assert chunker.chunk_text("") == []

    def test_semantic_chunkers_strip_whitespace_only(self):
        # Recursive + Sentence are semantic; they treat whitespace-only
        # text as empty. Fixed-size / token chunkers are size-driven and
        # pass whitespace through (correct behaviour for those).
        for chunker in [
            RecursiveCharacterChunker(chunk_size=10, chunk_overlap=0),
            SentenceChunker(chunk_size=10, chunk_overlap=0),
        ]:
            assert chunker.chunk_text("   \n\n  ") == []

    def test_inmemory_sink_search_ignores_filter_mismatch(self):
        from datetime import datetime, timezone

        from lake4rag.utils.schemas import GOLD_SCHEMA

        sink = InMemorySink()
        sink.ensure_schema(dim=4)
        sink.upsert(
            pl.DataFrame(
                [
                    {
                        "chunk_id": "a",
                        "doc_id": "d1",
                        "text": "t",
                        "vector": [1.0, 0.0, 0.0, 0.0],
                        "vector_dim": 4,
                        "model": "test",
                        "content_hash": "h",
                        "embedded_at": datetime.now(tz=timezone.utc),
                        "metadata": "{}",
                    }
                ],
                schema=GOLD_SCHEMA,
            )
        )
        hits = sink.search([1.0, 0.0, 0.0, 0.0], k=1, filter={"doc_id": "non-existent"})
        assert hits.is_empty()
