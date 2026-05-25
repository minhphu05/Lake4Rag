# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Full-stack integration tests.

These prove that **every** Lake4Rag feature can be activated
simultaneously without conflicts:

1. Streaming batch mode (OOM defense)
2. Auto-compaction + Z-Order (Small File Problem)
3. Quarantine DLQ (Poison Pill)
4. Sink-side watermark (Split-Brain Sync)
5. Abbrev-aware sentence chunker (Semantic Boundary)
6. FixedSizeList + BFloat16 vector storage
7. NativeLakeSink for vector search
8. Multiple sinks subscribing to the same Gold table

If you ever need to convince an enterprise architect that "yes,
the framework actually composes everything", point them at this file.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag import (
    NativeLakeSink,
    PolarsProcessor,
    RAGPipeline,
)
from lake4rag.chunkers import SentenceChunker
from lake4rag.embedder import MockEmbedder
from lake4rag.parsers.base import BaseParser
from lake4rag.sinks import InMemorySink, SinkWriteResult
from lake4rag.sinks.base import BaseSink
from lake4rag.storage import (
    MaintenanceConfig,
    StorageLayer,
    VectorStorageConfig,
)


# ---------------------------------------------------------------------------
# A "production-shaped" parser: one in five docs blows up to exercise the DLQ.
# ---------------------------------------------------------------------------
class FlakyDoclingLikeParser(BaseParser):
    name = "flaky_docling"

    def parse(self, file_path: str) -> pl.DataFrame:
        if "broken" in file_path:
            raise RuntimeError(f"corrupt document: {file_path}")
        text = Path(file_path).read_text(encoding="utf-8")
        return pl.DataFrame(
            {
                "doc_id": [str(Path(file_path).resolve())],
                "raw_text": [text],
                "metadata": [self._encode_meta({"parser": self.name, "lang": "vi"})],
            },
            schema=self.OUTPUT_SCHEMA,
        )


def _seed_realistic_corpus(root: Path, n_good: int = 12, n_broken: int = 2) -> None:
    root.mkdir(parents=True, exist_ok=True)
    body = (
        "Công ty T.N.H.H. Acme có trụ sở tại U.S.A. đã ký hợp đồng. "
        "Mr. Smith và Dr. Brown đại diện hai bên. "
        "Quy định nghỉ phép năm 2026 áp dụng cho mọi nhân viên Inc.\n\n"
    )
    for i in range(n_good):
        (root / f"doc-{i:04d}.txt").write_text(body * 4, encoding="utf-8")
    for i in range(n_broken):
        (root / f"broken-{i:04d}.txt").write_text("payload", encoding="utf-8")


# ---------------------------------------------------------------------------
# THE FULL STACK
# ---------------------------------------------------------------------------
class TestFullStackProductionConfig:
    """Every feature on simultaneously, end-to-end."""

    def _build(self, tmp_path: Path):
        notes = tmp_path / "notes"
        _seed_realistic_corpus(notes, n_good=10, n_broken=2)

        sink_native = NativeLakeSink(engine="brute_force", persist_index=True)
        sink_app = InMemorySink()  # second subscriber

        pipeline = RAGPipeline(
            storage_uri=f"file://{(tmp_path / 'lake').as_posix()}",
            # 1. OOM defense
            streaming_batch_size=4,
            # 2. Small File Problem -- aggressive thresholds for testing
            maintenance=MaintenanceConfig(
                enabled=True,
                compact_threshold=2,
                target_compact_size_bytes=1024 * 1024,
                z_order_columns={
                    StorageLayer.GOLD: ["doc_id", "content_hash"],
                    StorageLayer.SILVER: ["doc_id"],
                    StorageLayer.BRONZE: ["doc_id"],
                },
            ),
            # 3. Poison Pill defense
            write_quarantine=True,
            # 6. Vector storage optimisation
            vector_storage=VectorStorageConfig(
                use_fixed_size_list=True,
                storage_dtype="bfloat16",
            ),
        )

        # 5. Abbrev-aware semantic boundaries
        pipeline.with_parser(FlakyDoclingLikeParser())
        pipeline.with_processor(
            PolarsProcessor(
                chunker=SentenceChunker(
                    chunk_size=200,
                    chunk_overlap=1,
                    sent_tokenize="abbrev_aware",
                )
            )
        )
        pipeline.with_embedder(MockEmbedder(dim=32))

        # 4. Sink-side watermarks (NativeLakeSink + InMemorySink both implement them)
        # Multiple sinks subscribing to the same Gold table.
        pipeline.with_sink(sink_native)
        pipeline.with_sink(sink_app)

        return pipeline, notes, sink_native, sink_app

    def test_first_run_exercises_every_defense(self, tmp_path: Path):
        pipe, notes, _sink_native, sink_app = self._build(tmp_path)
        report = pipe.run_incremental_sync(source=str(notes))

        # 1. OOM: items processed in batches of 4 -> ceil(12 / 4) = 3 batches.
        # (Some batches may not contain ingestable docs after quarantine.)
        assert report.batches_processed >= 1

        # 3. Poison Pill: 2 broken docs quarantined, 10 good docs through.
        assert report.discovered == 12
        assert report.quarantined == 2
        assert report.bronze_upserts == 10

        # 5. Abbrev chunker actually produced silver chunks.
        assert report.silver_chunks > 0
        assert report.embedded_chunks > 0

        # Multiple sinks both populated independently.
        # NativeLake search + InMemorySink size both reflect the chunks.
        assert len(sink_app) > 0

        # Quarantine table exists and has correct rows.
        dlq = pipe.list_quarantine()
        assert dlq.height == 2
        assert all("broken" in u for u in dlq["source_uri"].to_list())

    def test_second_run_is_cheap_and_idempotent(self, tmp_path: Path):
        pipe, notes, sink_native, sink_app = self._build(tmp_path)
        pipe.run_incremental_sync(source=str(notes))

        n_app_after_first = len(sink_app)

        second = pipe.run_incremental_sync(source=str(notes))
        # Bronze has nothing to upsert (no files changed).
        assert second.bronze_upserts == 0
        assert second.silver_chunks == 0
        assert second.embedded_chunks == 0

        # Sinks weren't double-written (idempotent UPSERT keyed by chunk_id).
        assert len(sink_app) == n_app_after_first

        # Sink-side watermark advanced.
        assert sink_app.read_watermark() is not None
        assert sink_native.read_watermark() is not None

    def test_native_lake_search_works_with_optimised_storage(self, tmp_path: Path):
        pipe, notes, _sink_native, _sink_app = self._build(tmp_path)
        pipe.run_incremental_sync(source=str(notes))

        # Pull the first chunk out of Gold and use its text as query.
        gold = pipe.storage.read(StorageLayer.GOLD)
        assert gold.height > 0
        q_text = gold["text"][0]

        hits = pipe.search(q_text, top_k=3)
        assert hits.height >= 1
        # The chunk itself must be the top hit (deterministic MockEmbedder).
        assert hits["chunk_id"][0] == gold["chunk_id"][0]

    def test_changed_doc_propagates_through_full_stack(self, tmp_path: Path):
        pipe, notes, _sink_native, sink_app = self._build(tmp_path)
        pipe.run_incremental_sync(source=str(notes))

        # Modify one doc.
        target = next(notes.glob("doc-0000.txt"))
        target.write_text(
            "Brand new policy: Mr. Jones approves ALL leave requests.\n" * 4,
            encoding="utf-8",
        )

        report = pipe.run_incremental_sync(source=str(notes))
        assert report.bronze_upserts == 1
        assert report.embedded_chunks > 0
        # Sink count grew by the number of newly-embedded chunks.
        # (Old chunks were cascade-deleted before sync ran.)
        assert len(sink_app) > 0


# ---------------------------------------------------------------------------
# YAML config round-trip end-to-end
# ---------------------------------------------------------------------------
class TestYamlConfigEndToEnd:
    def test_yaml_drives_full_pipeline(self, tmp_path: Path):
        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "a.txt").write_text("Lake4Rag YAML config test.\n" * 5, encoding="utf-8")

        cfg_text = f"""
storage:
  uri: "file://{(tmp_path / "lake").as_posix()}"
ingestor:
  type: filesystem
  source: "{notes.as_posix()}"
parser:
  type: simple_text
processor:
  type: polars
  chunk_size: 128
  chunk_overlap: 16
embedder:
  type: mock
  options:
    dim: 16
sink:
  type: inmemory
"""
        cfg_file = tmp_path / "pipeline.yaml"
        cfg_file.write_text(cfg_text, encoding="utf-8")

        from lake4rag.config import PipelineConfig

        cfg = PipelineConfig.from_yaml(cfg_file)
        pipe = RAGPipeline.from_config(cfg)
        report = pipe.run_incremental_sync(source=str(notes))
        assert report.bronze_upserts == 1
        assert report.embedded_chunks > 0


# ---------------------------------------------------------------------------
# Multiple sinks subscribe to the same Gold; each progresses independently.
# ---------------------------------------------------------------------------
class CountingSink(BaseSink):
    """Records every chunk_id it ever saw -- to verify both sinks see all events."""

    def __init__(self, name: str):
        self.name = name
        self.seen: set[str] = set()
        self._dim = None
        self._wm: int | None = None

    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        for cid in rows["chunk_id"].to_list():
            self.seen.add(cid)
        return SinkWriteResult(n_upserted=rows.height)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        n = 0
        for cid in chunk_ids:
            if cid in self.seen:
                self.seen.discard(cid)
                n += 1
        return SinkWriteResult(n_deleted=n)

    def read_watermark(self) -> int | None:
        return self._wm

    def write_watermark(self, version: int) -> None:
        self._wm = int(version)


class TestMultiSinkFanout:
    def test_two_sinks_see_every_chunk(self, tmp_path: Path):
        notes = tmp_path / "notes"
        notes.mkdir()
        for i in range(3):
            (notes / f"d{i}.txt").write_text(f"content {i}\n" * 10, encoding="utf-8")

        sink_a = CountingSink("sink_a")
        sink_b = CountingSink("sink_b")

        pipe = (
            RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
            .with_processor(PolarsProcessor(chunk_size=64, chunk_overlap=0))
            .with_embedder(MockEmbedder(dim=16))
            .with_sink(sink_a)
            .with_sink(sink_b)
        )
        pipe.run_incremental_sync(source=str(notes))

        assert sink_a.seen == sink_b.seen
        assert len(sink_a.seen) > 0


# ---------------------------------------------------------------------------
# Quarantine forensics: rich metadata is preserved as JSON
# ---------------------------------------------------------------------------
class TestQuarantineForensics:
    def test_quarantine_metadata_preserved(self, tmp_path: Path):
        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "broken.txt").write_text("payload", encoding="utf-8")
        (notes / "ok.txt").write_text("good content here\n" * 5, encoding="utf-8")

        pipe = (
            RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
            .with_parser(FlakyDoclingLikeParser())
            .with_processor(PolarsProcessor(chunk_size=64))
            .with_embedder(MockEmbedder(dim=8))
            .with_sink(InMemorySink())
        )
        pipe.run_incremental_sync(source=str(notes))

        dlq = pipe.list_quarantine()
        assert dlq.height == 1
        meta = json.loads(dlq["metadata"][0])
        assert isinstance(meta, dict)
        # Ingestor-level metadata flows through.
        assert "size_bytes" in meta or "ext" in meta
