# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Universal-handling tests.

These tests prove that **any** valid Parser/Chunker/Embedder/Sink
subclass plugs into the framework without modification. They are the
canonical "BYOC / BYOE / BYOP / BYOS" demonstration.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag import RAGPipeline
from lake4rag.chunkers import BaseChunker
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers.base import BaseParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.testing import (
    assert_valid_chunker,
    assert_valid_embedder,
    assert_valid_parser,
    assert_valid_sink,
)


# ---------------------------------------------------------------------------
# Custom Parser (BYOP)
# ---------------------------------------------------------------------------
class UpperCaseTextParser(BaseParser):
    """Returns uppercase content -- demonstrates schema-conforming custom parser."""

    name = "uppercase"

    def parse(self, file_path: str) -> pl.DataFrame:
        text = Path(file_path).read_text(encoding="utf-8").upper()
        return pl.DataFrame(
            {
                "doc_id": [str(Path(file_path).resolve())],
                "raw_text": [text],
                "metadata": [self._encode_meta({"parser": self.name})],
            },
            schema=self.OUTPUT_SCHEMA,
        )


# ---------------------------------------------------------------------------
# Custom Chunker (BYOC)
# ---------------------------------------------------------------------------
class WordCountChunker(BaseChunker):
    """Splits every N words -- demonstrates dependency-free custom chunker."""

    name = "word_count"

    def __init__(self, *, words_per_chunk: int = 10):
        self.words_per_chunk = words_per_chunk

    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        words = text.split()
        n = self.words_per_chunk
        return [" ".join(words[i : i + n]) for i in range(0, len(words), n)]


# ---------------------------------------------------------------------------
# Custom Embedder (BYOE)
# ---------------------------------------------------------------------------
class WordCountEmbedder(BaseEmbedder):
    """Stupid demo embedder: one float per text length bucket."""

    name = "wordcount"
    model = "wordcount-v1"
    dim = 4
    batch_size = 32
    max_retries = 1

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            n = len((t or "").split())
            out.append([float(n % 10), float(n // 10), float(len(t)), 0.0])
        return out


# ---------------------------------------------------------------------------
# Custom Sink (BYOS)
# ---------------------------------------------------------------------------
class CapturingSink(BaseSink):
    """In-process sink that records every operation -- great for tests."""

    name = "capturing"

    def __init__(self):
        self.upserts: list[pl.DataFrame] = []
        self.deletes: list[list[str]] = []
        self._dim: int | None = None
        self._closed = False
        self._stored: set[str] = set()

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(recommended_batch_size=10)

    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        self.upserts.append(rows)
        for cid in rows["chunk_id"].to_list():
            self._stored.add(cid)
        return SinkWriteResult(n_upserted=rows.height)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        ids = list(chunk_ids)
        self.deletes.append(ids)
        n = 0
        for cid in ids:
            if cid in self._stored:
                self._stored.discard(cid)
                n += 1
        return SinkWriteResult(n_deleted=n)

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------
# Each custom impl passes the conformance helpers
# ---------------------------------------------------------------------------
def test_custom_parser_passes_assert_valid(tmp_path: Path):
    p = tmp_path / "x.txt"
    p.write_text("hello", encoding="utf-8")
    assert_valid_parser(UpperCaseTextParser(), sample_files=[str(p)])


def test_custom_chunker_passes_assert_valid():
    assert_valid_chunker(WordCountChunker(words_per_chunk=5))


def test_custom_embedder_passes_assert_valid():
    assert_valid_embedder(WordCountEmbedder())


def test_custom_sink_passes_assert_valid():
    assert_valid_sink(CapturingSink())


# ---------------------------------------------------------------------------
# All four custom impls compose into a working pipeline
# ---------------------------------------------------------------------------
def test_all_custom_components_work_in_pipeline(tmp_path: Path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "n.txt").write_text("Lake4Rag means data ops for RAG. " * 20, encoding="utf-8")

    sink = CapturingSink()
    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(UpperCaseTextParser())
        .with_processor(PolarsProcessor(chunker=WordCountChunker(words_per_chunk=5)))
        .with_embedder(WordCountEmbedder())
        .with_sink(sink)
    )

    report = pipe.run_incremental_sync(source=str(notes))
    assert report.discovered == 1
    assert report.bronze_upserts == 1
    assert report.embedded_chunks > 0
    assert report.sink_upserts == report.embedded_chunks
    # Custom parser produced uppercase content -> Bronze raw_text is uppercase.
    bronze = pipe.storage.read_bronze() if hasattr(pipe.storage, "read_bronze") else None
    if bronze is None:
        from lake4rag.storage import StorageLayer

        bronze = pipe.storage.read(StorageLayer.BRONZE)
    assert bronze["raw_text"][0] == bronze["raw_text"][0].upper()
    # CapturingSink saw at least one upsert
    assert len(sink.upserts) >= 1


# ---------------------------------------------------------------------------
# A parser that returns multiple rows per file is acceptable
# ---------------------------------------------------------------------------
class MultiRowParser(BaseParser):
    name = "multi"

    def parse(self, file_path: str) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "doc_id": [f"{file_path}#a", f"{file_path}#b"],
                "raw_text": ["row a content", "row b content"],
                "metadata": [self._encode_meta({"parser": self.name, "i": 0})] * 2,
            },
            schema=self.OUTPUT_SCHEMA,
        )


def test_multi_row_parser_in_pipeline(tmp_path: Path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "doc.txt").write_text("ignored", encoding="utf-8")

    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(MultiRowParser())
        .with_processor(PolarsProcessor(chunk_size=64, chunk_overlap=0))
        .with_embedder(WordCountEmbedder())
        .with_sink(CapturingSink())
    )
    report = pipe.run_incremental_sync(source=str(notes))
    assert report.bronze_upserts == 2
