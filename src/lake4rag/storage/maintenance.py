# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Auto-maintenance configuration & runner for Delta tables.

Solves the **Small File Problem**: every 5-minute incremental sync
appends a tiny Parquet to Bronze/Silver/Gold. Without compaction, a
30-day pipeline produces hundreds of thousands of < 1 KB files and
read latency degrades from seconds to minutes.

The :class:`MaintenanceRunner` checks file counts on each layer after
a sync; if the count exceeds ``compact_threshold`` it triggers
``storage.optimize(layer)``. It can also schedule periodic vacuums
to reclaim disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lake4rag.storage.base import BaseStorage, StorageLayer
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


def _default_z_order_columns() -> dict[StorageLayer, list[str]]:
    """Default Z-Order columns per layer.

    The defaults co-locate chunks of the same document in the same
    Parquet file. When a doc is amended, the cascade-delete read
    only needs to crack open one Parquet -- not scan terabytes.
    """
    return {
        StorageLayer.BRONZE: ["doc_id"],
        StorageLayer.SILVER: ["doc_id", "content_hash"],
        StorageLayer.GOLD: ["doc_id", "content_hash"],
    }


@dataclass
class MaintenanceConfig:
    """Knobs for :class:`MaintenanceRunner`.

    Defaults are conservative for a typical RAG workload (hourly
    sync, hundreds of thousands of chunks). Tune up the threshold for
    high-frequency syncs.
    """

    enabled: bool = True
    compact_threshold: int = 50
    """Trigger ``optimize()`` when the layer has more than this many
    active files. Per-layer override possible via :attr:`per_layer_thresholds`."""

    per_layer_thresholds: dict[StorageLayer, int] = field(default_factory=dict)

    target_compact_size_bytes: int = 256 * 1024 * 1024  # 256 MB

    vacuum_after_optimize: bool = False
    """Run ``vacuum`` after compaction so the small files are deleted
    from disk. Off by default because vacuum has aggressive retention
    semantics."""

    vacuum_retention_hours: int = 168  # 7 days

    layers: tuple[StorageLayer, ...] = (
        StorageLayer.BRONZE,
        StorageLayer.SILVER,
        StorageLayer.GOLD,
    )

    z_order_columns: dict[StorageLayer, list[str]] = field(default_factory=_default_z_order_columns)
    """Per-layer columns to Z-Order on during compaction.

    Z-Order co-locates rows with similar values in the same Parquet
    files, dramatically improving data-skipping for filter queries
    on those columns. ``None`` (or an empty list) for a layer falls
    back to plain ``compact()``.
    """


@dataclass
class MaintenanceReport:
    """What the runner did."""

    optimized: dict[StorageLayer, tuple[int, int]] = field(default_factory=dict)
    """Per layer: (files_before, files_after)."""

    vacuumed: dict[StorageLayer, int] = field(default_factory=dict)
    """Per layer: files removed by vacuum."""

    skipped_below_threshold: list[StorageLayer] = field(default_factory=list)


class MaintenanceRunner:
    """Glue between :class:`BaseStorage` and :class:`MaintenanceConfig`."""

    def __init__(self, storage: BaseStorage, config: MaintenanceConfig | None = None):
        self.storage = storage
        self.config = config or MaintenanceConfig()

    def run(self, *, force: bool = False) -> MaintenanceReport:
        """Run maintenance on every configured layer.

        Args:
            force: if True, ignore the threshold and compact anyway.
        """
        report = MaintenanceReport()
        if not self.config.enabled:
            return report

        for layer in self.config.layers:
            try:
                threshold = self.config.per_layer_thresholds.get(
                    layer, self.config.compact_threshold
                )
                files_before = self.storage.count_files(layer)
                if not force and files_before <= threshold:
                    report.skipped_below_threshold.append(layer)
                    continue

                z_cols = self.config.z_order_columns.get(layer)
                files_after = self.storage.optimize(
                    layer,
                    target_size_bytes=self.config.target_compact_size_bytes,
                    z_order=z_cols,
                )
                report.optimized[layer] = (files_before, files_after)

                if self.config.vacuum_after_optimize:
                    removed = self.storage.vacuum(
                        layer, retention_hours=self.config.vacuum_retention_hours
                    )
                    report.vacuumed[layer] = removed
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Maintenance on %s failed: %r", layer, e)

        return report


__all__ = ["MaintenanceConfig", "MaintenanceReport", "MaintenanceRunner"]
