# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""End-to-end pipeline test against the local file:// + InMemorySink stack."""

from __future__ import annotations

from pathlib import Path

import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag import RAGPipeline
from lake4rag.embedder import MockEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink


def _build(uri: str, sink: InMemorySink) -> RAGPipeline:
    return (
        RAGPipeline(storage_uri=uri)
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_embedder(MockEmbedder(dim=32))
        .with_sink(sink)
    )


def test_pipeline_first_run_populates_sink(tmp_path: Path, tiny_corpus: Path):
    sink = InMemorySink()
    pipe = _build(f"file://{(tmp_path / 'lake').as_posix()}", sink)

    report = pipe.run_incremental_sync(source=str(tiny_corpus))
    assert report.discovered == 2
    assert report.bronze_upserts == 2
    assert report.silver_chunks > 0
    assert report.embedded_chunks == report.silver_chunks
    assert report.sink_upserts == report.silver_chunks
    assert len(sink) == report.silver_chunks


def test_pipeline_idempotent_second_run(tmp_path: Path, tiny_corpus: Path):
    sink = InMemorySink()
    pipe = _build(f"file://{(tmp_path / 'lake').as_posix()}", sink)

    pipe.run_incremental_sync(source=str(tiny_corpus))
    n_after_first = len(sink)

    second = pipe.run_incremental_sync(source=str(tiny_corpus))
    assert second.bronze_upserts == 0
    assert second.silver_chunks == 0
    assert second.embedded_chunks == 0
    assert len(sink) == n_after_first


def test_pipeline_picks_up_new_file(tmp_path: Path, tiny_corpus: Path):
    sink = InMemorySink()
    pipe = _build(f"file://{(tmp_path / 'lake').as_posix()}", sink)
    pipe.run_incremental_sync(source=str(tiny_corpus))
    n_initial = len(sink)

    (tiny_corpus / "gamma.txt").write_text("brand new file\n" * 20, encoding="utf-8")

    second = pipe.run_incremental_sync(source=str(tiny_corpus))
    assert second.bronze_upserts == 1
    assert second.embedded_chunks > 0
    assert len(sink) > n_initial


def test_pipeline_search_through_sink(tmp_path: Path, tiny_corpus: Path):
    sink = InMemorySink()
    pipe = _build(f"file://{(tmp_path / 'lake').as_posix()}", sink)
    pipe.run_incremental_sync(source=str(tiny_corpus))

    embedder = MockEmbedder(dim=32)
    [q] = embedder.embed_batch(["medallion architecture"])
    hits = sink.search(q, k=3)
    assert hits.height <= 3
    assert "score" in hits.columns


def test_pipeline_changed_file_re_embeds(tmp_path: Path, tiny_corpus: Path):
    sink = InMemorySink()
    pipe = _build(f"file://{(tmp_path / 'lake').as_posix()}", sink)
    pipe.run_incremental_sync(source=str(tiny_corpus))

    # Modify alpha.txt
    (tiny_corpus / "alpha.txt").write_text(
        "TOTALLY new content for alpha file. " * 10, encoding="utf-8"
    )
    report = pipe.run_incremental_sync(source=str(tiny_corpus))
    assert report.bronze_upserts == 1
    assert report.embedded_chunks > 0
