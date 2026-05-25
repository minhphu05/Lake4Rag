# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract processor.

A processor consumes Bronze rows and produces Silver rows. The
returned DataFrame must conform to :data:`SILVER_SCHEMA`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import polars as pl

from lake4rag.utils.schemas import SILVER_SCHEMA, validate_schema


class BaseProcessor(ABC):
    """Turn Bronze rows into Silver chunks."""

    name: str = "base"

    OUTPUT_SCHEMA: ClassVar[dict[str, pl.DataType]] = SILVER_SCHEMA

    @abstractmethod
    def process(self, bronze_df: pl.DataFrame) -> pl.DataFrame:
        """Chunk the given Bronze DataFrame into Silver rows."""

    def _validate(self, df: pl.DataFrame) -> pl.DataFrame:
        validate_schema(df, self.OUTPUT_SCHEMA, where=f"processor:{self.name}")
        return df.select(list(self.OUTPUT_SCHEMA.keys()))
