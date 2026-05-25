# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract storage interface.

The default implementation is :class:`lake4rag.storage.DeltaLakeStorage`,
but the contract here is small enough that a future Iceberg-backed
storage can drop in without changes to higher layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    pass


class StorageLayer(str, Enum):
    """Logical tables Lake4Rag persists.

    Three Medallion layers (Bronze / Silver / Gold) plus a Quarantine
    Dead-Letter-Queue table for parser failures.
    """

    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"
    QUARANTINE = "quarantine"


@dataclass(frozen=True)
class ChangeEvent:
    """A single Change Data Feed event consumed by sinks.

    ``op`` is one of:

    * ``"insert"`` -- a new row in Gold.
    * ``"update"`` -- an existing chunk_id was re-embedded (e.g. text
      changed). Sinks should treat this as an idempotent upsert.
    * ``"delete"`` -- the chunk_id no longer exists in Gold and should
      be removed downstream.
    """

    op: str
    chunk_id: str
    row: dict[str, Any] | None  # full Gold row for insert/update; None for delete
    version: int  # Delta version that produced this event


class BaseStorage(ABC):
    """Read / write the three Medallion layers."""

    @abstractmethod
    def exists(self, layer: StorageLayer) -> bool:
        """Return ``True`` if the underlying table for ``layer`` exists."""

    @abstractmethod
    def read(self, layer: StorageLayer, *, columns: list[str] | None = None) -> pl.DataFrame:
        """Read the entire layer as a Polars DataFrame.

        ``columns`` lets callers prune unused columns (especially the
        big ``embedding`` column on Gold).
        """

    @abstractmethod
    def append(self, layer: StorageLayer, df: pl.DataFrame) -> int:
        """Append rows to ``layer``. Returns the new table version."""

    @abstractmethod
    def merge(
        self,
        layer: StorageLayer,
        df: pl.DataFrame,
        *,
        key: str,
    ) -> int:
        """Idempotent upsert keyed by ``key``. Returns the new table version."""

    @abstractmethod
    def delete(self, layer: StorageLayer, *, predicate: str) -> int:
        """Delete rows from ``layer`` matching the SQL-style ``predicate``."""

    @abstractmethod
    def current_version(self, layer: StorageLayer) -> int:
        """Return the current (latest) table version for ``layer``."""

    @abstractmethod
    def iter_changes(
        self,
        layer: StorageLayer,
        *,
        starting_version: int,
        key: str,
        columns: list[str] | None = None,
    ) -> list[ChangeEvent]:
        """Yield Change Data Feed events for ``layer`` since ``starting_version``.

        Args:
            layer: Layer whose CDF to consume.
            starting_version: Read events strictly *after* this Delta version.
            key: Primary key column (e.g. ``chunk_id``).
            columns: Optional projection -- pass ``[key]`` for a
                **tombstone-aware** read that skips the heavy
                ``vector`` column.

        Concrete implementations are free to return a list (eager) or a
        generator (lazy); we type as ``list`` for simplicity but treat
        it as iterable everywhere.
        """

    # ------------------------------------------------------------------
    # Optional capabilities (sane defaults provided)
    # ------------------------------------------------------------------
    def scan(self, layer: StorageLayer, *, columns: list[str] | None = None) -> pl.LazyFrame:
        """Return a lazy view of the layer for streaming-friendly reads.

        Default implementation falls back to an eager ``read`` followed
        by ``.lazy()``. Storage backends that can scan partitions
        without materialising the whole table (e.g. DeltaLakeStorage
        via ``pyarrow.dataset``) should override.
        """
        return self.read(layer, columns=columns).lazy()

    def count_files(self, layer: StorageLayer) -> int:
        """Approximate count of underlying data files in the layer.

        Used by the auto-compaction heuristic to detect the
        "small file problem". Default returns ``0`` (no maintenance
        needed).
        """
        return 0

    def vacuum(
        self,
        layer: StorageLayer,
        *,
        retention_hours: int = 168,
        dry_run: bool = False,
    ) -> int:
        """Reclaim storage by removing old data files.

        Returns the number of files that were (or would have been)
        removed. No-op by default.
        """
        return 0

    def optimize(
        self,
        layer: StorageLayer,
        *,
        target_size_bytes: int = 256 * 1024 * 1024,
        z_order: list[str] | None = None,
    ) -> int:
        """Compact small files into bigger ones.

        Args:
            layer: The Medallion layer to compact.
            target_size_bytes: Target Parquet file size produced by
                bin-packing.
            z_order: When non-empty, Z-Order the data on these
                columns (clusters similar values into the same
                files for cheap data-skipping later). When None /
                empty, run plain ``compact()``.

        Returns:
            Number of *resulting* compacted files. No-op by default.
        """
        return 0
