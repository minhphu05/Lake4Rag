# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Vector storage optimisation tests.

Cover the three Parquet-cost defenses:

1. ``FixedSizeList`` cast -- denser bytes, no per-row offsets.
2. Float16 / BFloat16 quantisation -- ~50 % smaller files.
3. Schema validation accepts both ``List`` and ``Array`` dtypes.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from lake4rag.storage.vector_optimization import (
    VectorStorageConfig,
    cast_vector_for_storage,
    cast_vector_from_storage,
)
from lake4rag.utils.schemas import GOLD_SCHEMA, validate_schema


def _gold_df(vectors: list[list[float]]) -> pl.DataFrame:
    from datetime import datetime, timezone

    n = len(vectors)
    now = datetime.now(tz=timezone.utc)
    return pl.DataFrame(
        [
            {
                "chunk_id": f"c{i}",
                "doc_id": "d",
                "text": f"text-{i}",
                "vector": vectors[i],
                "vector_dim": len(vectors[0]),
                "model": "test",
                "content_hash": f"h{i}",
                "embedded_at": now,
                "metadata": "{}",
            }
            for i in range(n)
        ],
        schema=GOLD_SCHEMA,
    )


# ---------------------------------------------------------------------------
# VectorStorageConfig validation
# ---------------------------------------------------------------------------
class TestConfigValidation:
    def test_default_is_safe(self):
        cfg = VectorStorageConfig()
        assert cfg.use_fixed_size_list is True
        assert cfg.storage_dtype == "float32"
        assert cfg.cast_back_on_read is True

    def test_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="storage_dtype"):
            VectorStorageConfig(storage_dtype="float8")  # type: ignore[arg-type]

    def test_config_is_immutable(self):
        cfg = VectorStorageConfig()
        with pytest.raises(Exception):  # frozen=True dataclass
            cfg.use_fixed_size_list = False  # type: ignore[misc]


# ---------------------------------------------------------------------------
# cast_vector_for_storage -- FixedSizeList path
# ---------------------------------------------------------------------------
class TestFixedSizeListCast:
    def test_cast_list_to_array(self):
        df = _gold_df([[1.0, 2.0, 3.0, 4.0]] * 3)
        cfg = VectorStorageConfig(use_fixed_size_list=True)
        out = cast_vector_for_storage(df, config=cfg, dim=4)
        assert isinstance(out.schema["vector"], pl.Array)
        # Width is 4 (or `size` depending on Polars version).
        assert out.schema["vector"].size == 4

    def test_cast_disabled_keeps_list(self):
        df = _gold_df([[1.0, 2.0, 3.0]] * 2)
        cfg = VectorStorageConfig(use_fixed_size_list=False)
        out = cast_vector_for_storage(df, config=cfg, dim=3)
        assert isinstance(out.schema["vector"], pl.List)

    def test_empty_dataframe_is_passthrough(self):
        df = pl.DataFrame(schema=GOLD_SCHEMA)
        cfg = VectorStorageConfig()
        out = cast_vector_for_storage(df, config=cfg, dim=8)
        assert out.is_empty()

    def test_dim_inferred_from_data(self):
        df = _gold_df([[0.5, 0.6, 0.7, 0.8, 0.9]] * 2)
        cfg = VectorStorageConfig(use_fixed_size_list=True)
        out = cast_vector_for_storage(df, config=cfg, dim=None)
        assert isinstance(out.schema["vector"], pl.Array)
        assert out.schema["vector"].size == 5


# ---------------------------------------------------------------------------
# cast_vector_from_storage -- Array -> List on read
# ---------------------------------------------------------------------------
class TestCastBackOnRead:
    def test_array_cast_back_to_list(self):
        df = _gold_df([[1.0, 2.0, 3.0]] * 2)
        df = df.with_columns(pl.col("vector").cast(pl.Array(pl.Float32, 3)))
        assert isinstance(df.schema["vector"], pl.Array)

        cfg = VectorStorageConfig(cast_back_on_read=True)
        out = cast_vector_from_storage(df, config=cfg)
        assert isinstance(out.schema["vector"], pl.List)

    def test_cast_back_can_be_disabled(self):
        df = _gold_df([[1.0, 2.0, 3.0]] * 2)
        df = df.with_columns(pl.col("vector").cast(pl.Array(pl.Float32, 3)))
        cfg = VectorStorageConfig(cast_back_on_read=False)
        out = cast_vector_from_storage(df, config=cfg)
        assert isinstance(out.schema["vector"], pl.Array)


# ---------------------------------------------------------------------------
# Float16 / BFloat16 quantisation
# ---------------------------------------------------------------------------
class TestQuantisation:
    def test_float32_is_passthrough(self):
        # Use values that ARE exactly representable in Float32 (powers of 2).
        df = _gold_df([[0.5, 0.25, 0.125, 0.0625]] * 1)
        cfg = VectorStorageConfig(storage_dtype="float32")
        out = cast_vector_for_storage(df, config=cfg, dim=4)
        # Same value bit-for-bit.
        assert out["vector"][0].to_list() == [0.5, 0.25, 0.125, 0.0625]

    def test_float16_quantises_values(self):
        # A value that float16 can't represent exactly: 0.1
        df = _gold_df([[0.1, 0.2, 0.3, 0.4]] * 2)
        cfg = VectorStorageConfig(storage_dtype="float16", use_fixed_size_list=False)
        out = cast_vector_for_storage(df, config=cfg, dim=4)
        # The values are quantised but still float32-compatible.
        original = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        quantised = np.array(out["vector"][0].to_list(), dtype=np.float32)
        # Quantisation error is on the order of 1e-3 for these values.
        assert np.allclose(original, quantised, atol=1e-3)
        # But NOT bit-identical (proves quantisation actually happened).
        assert not np.allclose(original, quantised, atol=0.0)

    def test_bfloat16_quantises_values(self):
        df = _gold_df([[1.234567, 2.345678, 3.456789]] * 2)
        cfg = VectorStorageConfig(storage_dtype="bfloat16", use_fixed_size_list=False)
        out = cast_vector_for_storage(df, config=cfg, dim=3)
        original = np.array([1.234567, 2.345678, 3.456789], dtype=np.float32)
        quantised = np.array(out["vector"][0].to_list(), dtype=np.float32)
        # BF16 has 7-bit mantissa -- relative error ~1%.
        assert np.allclose(original, quantised, rtol=2e-2)


# ---------------------------------------------------------------------------
# Schema validator accepts both List and Array
# ---------------------------------------------------------------------------
class TestSchemaCompatibility:
    def test_list_passes_validation(self):
        df = _gold_df([[1.0, 2.0]] * 2)
        validate_schema(df, GOLD_SCHEMA, where="test")

    def test_array_passes_validation(self):
        df = _gold_df([[1.0, 2.0, 3.0]] * 2)
        df = df.with_columns(pl.col("vector").cast(pl.Array(pl.Float32, 3)))
        validate_schema(df, GOLD_SCHEMA, where="test")
