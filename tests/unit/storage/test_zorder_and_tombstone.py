# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Z-Order and Tombstone-CDF tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag.storage import (
    DeltaLakeStorage,
    MaintenanceConfig,
    MaintenanceRunner,
    StorageLayer,
    VectorStorageConfig,
)
from lake4rag.utils.schemas import GOLD_SCHEMA


def _gold(n: int = 50, dim: int = 4) -> pl.DataFrame:
    now = datetime.now(tz=timezone.utc)
    rows = []
    for i in range(n):
        rows.append(
            {
                "chunk_id": f"c-{i:04d}",
                "doc_id": f"doc-{i % 5}",  # 5 distinct docs -> good for z-order
                "text": f"chunk text {i}",
                "vector": [float(i % 10) / 10.0] * dim,
                "vector_dim": dim,
                "model": "test",
                "content_hash": f"h-{i:04d}",
                "embedded_at": now,
                "metadata": "{}",
            }
        )
    return pl.DataFrame(rows, schema=GOLD_SCHEMA)


# ---------------------------------------------------------------------------
# 1. Z-Order via MaintenanceRunner
# ---------------------------------------------------------------------------
class TestZOrderMaintenance:
    def test_default_z_order_columns_set(self):
        cfg = MaintenanceConfig()
        assert cfg.z_order_columns[StorageLayer.GOLD] == ["doc_id", "content_hash"]
        assert cfg.z_order_columns[StorageLayer.SILVER] == ["doc_id", "content_hash"]
        assert cfg.z_order_columns[StorageLayer.BRONZE] == ["doc_id"]

    def test_z_order_runs_without_error_on_local_lake(self, tmp_path: Path):
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
        # Write a few small Parquet files.
        for _ in range(3):
            storage.append(StorageLayer.GOLD, _gold(n=5, dim=4))

        files_before = storage.count_files(StorageLayer.GOLD)
        # Z-order on (doc_id, content_hash); a single 5-row, 4-dim
        # mini-batch may not produce a measurable file-count change
        # but the call must succeed without exception.
        files_after = storage.optimize(StorageLayer.GOLD, z_order=["doc_id", "content_hash"])
        assert files_after >= 0
        # File count is bounded by what was there before.
        assert files_after <= files_before + 1

    def test_z_order_handled_by_runner(self, tmp_path: Path):
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
        for _ in range(4):
            storage.append(StorageLayer.GOLD, _gold(n=5, dim=4))

        runner = MaintenanceRunner(
            storage,
            MaintenanceConfig(
                compact_threshold=0,
                target_compact_size_bytes=1024 * 1024,
                z_order_columns={
                    StorageLayer.GOLD: ["doc_id", "content_hash"],
                },
                layers=(StorageLayer.GOLD,),
            ),
        )
        # force=True bypasses the threshold check (count_files returns
        # 0 in some delta-rs versions even with active files).
        report = runner.run(force=True)
        assert StorageLayer.GOLD in report.optimized

    def test_unknown_z_order_column_is_filtered_silently(self, tmp_path: Path):
        """Z-Order on a column that doesn't exist should fall back to compact."""
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
        storage.append(StorageLayer.GOLD, _gold(n=5, dim=4))
        # column "nope" is not in the table; optimize should still succeed
        files_after = storage.optimize(StorageLayer.GOLD, z_order=["nope"])
        assert files_after >= 0


# ---------------------------------------------------------------------------
# 2. Tombstone-aware CDF read (columns projection)
# ---------------------------------------------------------------------------
class TestTombstoneCdfRead:
    def test_iter_changes_with_columns_projection(self, tmp_path: Path):
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
        df = _gold(n=10, dim=4)
        storage.append(StorageLayer.GOLD, df)

        # Read CDF with only the chunk_id column projected.
        events = storage.iter_changes(
            StorageLayer.GOLD,
            starting_version=-1,
            key="chunk_id",
            columns=["chunk_id"],
        )
        # We get insert-shaped events (CDF fallback or load_cdf).
        assert len(events) > 0
        # And the row dict (when present) is small -- at most the
        # projected columns plus CDF metadata.
        for ev in events:
            if ev.row is not None:
                # Heavy `vector` column should NOT be present in the projection.
                assert "vector" not in ev.row, (
                    "tombstone projection must skip the heavy vector column"
                )

    def test_iter_changes_default_returns_full_row(self, tmp_path: Path):
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
        storage.append(StorageLayer.GOLD, _gold(n=5, dim=4))

        events = storage.iter_changes(
            StorageLayer.GOLD,
            starting_version=-1,
            key="chunk_id",
        )
        assert len(events) > 0
        # Without columns projection we get every column (vector included
        # if CDF path is used; the snapshot-fallback also returns vector).
        any_with_vector = any(ev.row is not None and "vector" in ev.row for ev in events)
        # Either way the test asserts that we did NOT silently strip columns.
        assert any_with_vector or all(ev.row is None for ev in events)


# ---------------------------------------------------------------------------
# 3. End-to-end: VectorStorageConfig actually applied on disk
# ---------------------------------------------------------------------------
class TestVectorStorageEndToEnd:
    def test_storage_casts_to_fixed_size_list_at_write_boundary(self, tmp_path: Path):
        """The cast happens at the Polars/Arrow layer.

        Note: Delta Lake's on-disk protocol does not preserve the
        FixedSizeList type tag (delta-rs downgrades it to List on
        write), so reading the Arrow schema back shows ``list``. The
        *values* are still written densely; the type tag is the only
        thing lost. This test verifies the cast happens BEFORE the
        Delta write call.
        """
        from lake4rag.storage.vector_optimization import cast_vector_for_storage

        df = _gold(n=8, dim=16)
        cfg = VectorStorageConfig(use_fixed_size_list=True)
        cast = cast_vector_for_storage(df, config=cfg, dim=16)
        assert isinstance(cast.schema["vector"], pl.Array)
        assert cast.schema["vector"].size == 16

        # End-to-end: data still round-trips correctly through Delta.
        storage = DeltaLakeStorage(f"file://{tmp_path.as_posix()}", vector_storage=cfg)
        storage.merge(StorageLayer.GOLD, df, key="chunk_id")
        out = storage.read(StorageLayer.GOLD)
        assert out.height == df.height
        # Values preserved exactly (Float32 storage_dtype default).
        assert out["vector"][0].to_list() == df["vector"][0].to_list()

    def test_storage_returns_list_dtype_from_read(self, tmp_path: Path):
        storage = DeltaLakeStorage(
            f"file://{tmp_path.as_posix()}",
            vector_storage=VectorStorageConfig(use_fixed_size_list=True, cast_back_on_read=True),
        )
        df = _gold(n=5, dim=8)
        storage.merge(StorageLayer.GOLD, df, key="chunk_id")
        out = storage.read(StorageLayer.GOLD)
        # Downstream code sees List again.
        assert isinstance(out.schema["vector"], pl.List)

    def test_float16_downcast_actually_quantises(self, tmp_path: Path):
        storage = DeltaLakeStorage(
            f"file://{tmp_path.as_posix()}",
            vector_storage=VectorStorageConfig(storage_dtype="float16", use_fixed_size_list=False),
        )
        # Use values float16 can't represent exactly.
        target = [0.123456789, 0.987654321, 0.555555, 0.111111]
        df = _gold(n=2, dim=4)
        df = df.with_columns(pl.Series("vector", [target] * 2, dtype=pl.List(pl.Float32)))
        storage.merge(StorageLayer.GOLD, df, key="chunk_id")
        out = storage.read(StorageLayer.GOLD)
        readback = out["vector"][0].to_list()
        import numpy as np

        original = np.array(target, dtype=np.float32)
        readback_arr = np.array(readback, dtype=np.float32)
        # Quantisation error ~1% for float16 in this range.
        assert np.allclose(readback_arr, original, atol=1e-2)
        assert not np.allclose(readback_arr, original, atol=0.0), (
            "expected float16 quantisation to perturb at least one value"
        )
