# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Delta Lake storage backend powered by ``delta-rs`` (no JVM, no Spark).

The three Medallion layers are stored under a single root URI:

::

    <storage_uri>/
    ├── bronze/
    │   ├── _delta_log/
    │   └── *.parquet
    ├── silver/
    │   ├── _delta_log/
    │   └── *.parquet
    └── gold/
        ├── _delta_log/
        └── *.parquet

We rely exclusively on the ``deltalake`` Python package (a thin Python
binding around the Rust ``delta-rs`` crate) so the framework stays
JVM-free and pip-installable.
"""

from __future__ import annotations

import json
from typing import Any

import polars as pl
import pyarrow as pa

from lake4rag.storage.base import BaseStorage, ChangeEvent, StorageLayer
from lake4rag.storage.vector_optimization import (
    VectorStorageConfig,
    cast_vector_for_storage,
    cast_vector_from_storage,
)
from lake4rag.utils.logging import get_logger
from lake4rag.utils.schemas import (
    BRONZE_SCHEMA,
    GOLD_SCHEMA,
    QUARANTINE_SCHEMA,
    SILVER_SCHEMA,
    validate_schema,
)

logger = get_logger(__name__)

_LAYER_SCHEMA = {
    StorageLayer.BRONZE: BRONZE_SCHEMA,
    StorageLayer.SILVER: SILVER_SCHEMA,
    StorageLayer.GOLD: GOLD_SCHEMA,
    StorageLayer.QUARANTINE: QUARANTINE_SCHEMA,
}


class DeltaLakeStorage(BaseStorage):
    """Default Lake4Rag storage backend.

    Args:
        base_uri: Root location under which Bronze/Silver/Gold tables
            are placed. May be local (``file:///``), S3
            (``s3://``), ADLS (``abfss://``), GCS (``gs://``), or any
            other URI that ``delta-rs`` understands.
        storage_options: Provider-specific credentials / options
            forwarded verbatim to ``deltalake`` (see the delta-rs docs:
            https://delta-io.github.io/delta-rs/usage/loading-table/).
        enable_cdf: If True (default), Change Data Feed is enabled on
            new tables so the Syncer can track per-row changes.
    """

    def __init__(
        self,
        base_uri: str,
        *,
        storage_options: dict[str, str] | None = None,
        enable_cdf: bool = True,
        vector_storage: VectorStorageConfig | None = None,
    ) -> None:
        try:
            import deltalake  # noqa: F401  -- importability check
        except ImportError as e:
            raise ImportError(
                "DeltaLakeStorage requires the 'deltalake' package. "
                "It ships with the core install (`pip install lake4rag`). "
                "If you removed it, reinstall with: pip install deltalake"
            ) from e

        self._base = base_uri.rstrip("/")
        self._opts = storage_options or {}
        self._enable_cdf = enable_cdf
        self.vector_storage = vector_storage or VectorStorageConfig()

    # ------------------------------------------------------------------
    # URI helpers
    # ------------------------------------------------------------------
    def _path(self, layer: StorageLayer) -> str:
        return f"{self._base}/{layer.value}"

    def checkpoint_uri(self, sink_name: str) -> str:
        """Return the URI where a sink should record its watermark."""
        return f"{self._base}/_checkpoints/sink_{sink_name}.json"

    # ------------------------------------------------------------------
    # Existence / read
    # ------------------------------------------------------------------
    def exists(self, layer: StorageLayer) -> bool:
        from deltalake import DeltaTable
        from deltalake.exceptions import TableNotFoundError

        try:
            DeltaTable(self._path(layer), storage_options=self._opts)
            return True
        except TableNotFoundError:
            return False
        except Exception as e:  # pragma: no cover -- defensive
            logger.debug("exists(%s) raised %r", layer, e)
            return False

    def read(self, layer: StorageLayer, *, columns: list[str] | None = None) -> pl.DataFrame:
        if not self.exists(layer):
            schema = _LAYER_SCHEMA[layer]
            empty = {col: [] for col in (columns or schema.keys())}
            return pl.DataFrame(empty, schema={c: schema[c] for c in empty})

        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        arrow_tbl = dt.to_pyarrow_table(columns=columns)
        df = pl.from_arrow(arrow_tbl)  # type: ignore[assignment]
        # Vectors are written as FixedSizeList (pl.Array) for Parquet
        # density; cast back to List for downstream code compat.
        if layer == StorageLayer.GOLD:
            df = cast_vector_from_storage(df, config=self.vector_storage)
        return df  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def append(self, layer: StorageLayer, df: pl.DataFrame) -> int:
        return self._write(layer, df, mode="append")

    def merge(self, layer: StorageLayer, df: pl.DataFrame, *, key: str) -> int:
        """Upsert keyed by ``key`` using delta-rs ``MERGE``.

        The Polars / Arrow ``df`` is written as the *source* table and
        then merged into the existing Delta table; rows with a matching
        key are updated, others are inserted.
        """
        if df.is_empty():
            return self.current_version(layer)

        validate_schema(df, _LAYER_SCHEMA[layer], where=f"merge:{layer.value}")

        # Optimise vector column for Parquet (FixedSizeList + optional downcast).
        df = self._optimise_vector_for_write(df, layer)

        from deltalake import DeltaTable, write_deltalake

        path = self._path(layer)

        if not self.exists(layer):
            write_deltalake(
                path,
                df.to_arrow(),
                mode="overwrite",
                storage_options=self._opts,
                configuration=self._table_config(),
            )
            return DeltaTable(path, storage_options=self._opts).version()

        dt = DeltaTable(path, storage_options=self._opts)
        (
            dt.merge(
                source=df.to_arrow(),
                predicate=f"target.{key} = source.{key}",
                source_alias="source",
                target_alias="target",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        dt.update_incremental()
        return dt.version()

    def delete(self, layer: StorageLayer, *, predicate: str) -> int:
        if not self.exists(layer):
            return 0
        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        dt.delete(predicate=predicate)
        dt.update_incremental()
        return dt.version()

    def _write(self, layer: StorageLayer, df: pl.DataFrame, *, mode: str) -> int:
        if df.is_empty():
            return self.current_version(layer)

        validate_schema(df, _LAYER_SCHEMA[layer], where=f"{mode}:{layer.value}")

        from deltalake import DeltaTable, write_deltalake

        path = self._path(layer)
        keep = list(_LAYER_SCHEMA[layer].keys())
        df = df.select([c for c in keep if c in df.columns])

        # Optimise vector column for Parquet (FixedSizeList + optional downcast).
        df = self._optimise_vector_for_write(df, layer)

        write_deltalake(
            path,
            df.to_arrow(),
            mode=mode,
            storage_options=self._opts,
            configuration=self._table_config() if not self.exists(layer) else None,
            schema_mode="merge",
        )
        return DeltaTable(path, storage_options=self._opts).version()

    def _optimise_vector_for_write(
        self,
        df: pl.DataFrame,
        layer: StorageLayer,
    ) -> pl.DataFrame:
        """Apply :class:`VectorStorageConfig` to the ``vector`` column."""
        if layer != StorageLayer.GOLD:
            return df
        if "vector" not in df.columns or df.is_empty():
            return df
        return cast_vector_for_storage(df, config=self.vector_storage)

    def _table_config(self) -> dict[str, str] | None:
        if not self._enable_cdf:
            return None
        return {"delta.enableChangeDataFeed": "true"}

    # ------------------------------------------------------------------
    # Versioning / CDF
    # ------------------------------------------------------------------
    def current_version(self, layer: StorageLayer) -> int:
        if not self.exists(layer):
            return -1
        from deltalake import DeltaTable

        return DeltaTable(self._path(layer), storage_options=self._opts).version()

    def iter_changes(
        self,
        layer: StorageLayer,
        *,
        starting_version: int,
        key: str,
        columns: list[str] | None = None,
    ) -> list[ChangeEvent]:
        """Yield Change Data Feed events from ``starting_version`` (exclusive).

        We use the ``load_cdf`` API of ``deltalake`` when available, and
        fall back to a snapshot diff for older versions.

        ``columns`` lets the caller request a *tombstone-aware* read --
        e.g. pass ``columns=[key]`` to receive only the primary key
        for every change event, skipping the heavy ``vector`` column.
        """
        if not self.exists(layer):
            return []

        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        latest = dt.version()
        if latest <= starting_version:
            return []

        events: list[ChangeEvent] = []

        load_cdf = getattr(dt, "load_cdf", None)
        if load_cdf is not None and self._enable_cdf:
            try:
                kwargs: dict = {"starting_version": starting_version + 1}
                if columns:
                    cdf_cols = list(dict.fromkeys([*columns, "_change_type", "_commit_version"]))
                    kwargs["columns"] = cdf_cols
                cdf_arrow = load_cdf(**kwargs)
                if hasattr(cdf_arrow, "read_all"):
                    cdf_arrow = cdf_arrow.read_all()
                events.extend(self._cdf_arrow_to_events(cdf_arrow, key=key))
                return events
            except Exception as e:  # pragma: no cover -- defensive
                logger.warning("load_cdf failed (%r); falling back to snapshot diff.", e)

        # Fallback: full snapshot is treated as inserts (best-effort).
        full = self.read(layer, columns=columns)
        for row in full.iter_rows(named=True):
            events.append(ChangeEvent(op="insert", chunk_id=row[key], row=row, version=latest))
        return events

    @staticmethod
    def _cdf_arrow_to_events(table: pa.Table, *, key: str) -> list[ChangeEvent]:
        """Translate the CDF Arrow table into :class:`ChangeEvent`s."""
        events: list[ChangeEvent] = []
        op_col = "_change_type"
        ver_col = "_commit_version"
        rows = table.to_pylist()
        for row in rows:
            change_type = row.get(op_col, "")
            version = int(row.get(ver_col, -1))
            kid = row.get(key)
            if not kid:
                continue
            if change_type in ("insert", "update_postimage"):
                events.append(
                    ChangeEvent(
                        op="insert" if change_type == "insert" else "update",
                        chunk_id=str(kid),
                        row={k: v for k, v in row.items() if not k.startswith("_")},
                        version=version,
                    )
                )
            elif change_type == "delete":
                events.append(
                    ChangeEvent(op="delete", chunk_id=str(kid), row=None, version=version)
                )
        return events

    # ------------------------------------------------------------------
    # Streaming-friendly read
    # ------------------------------------------------------------------
    def scan(
        self,
        layer: StorageLayer,
        *,
        columns: list[str] | None = None,
    ) -> pl.LazyFrame:
        """Return a lazy ``pl.LazyFrame`` view of the layer.

        Implemented via PyArrow dataset so very large tables don't
        materialise in RAM until ``.collect(streaming=True)`` /
        ``.collect(engine='streaming')`` is called.
        """
        if not self.exists(layer):
            schema = _LAYER_SCHEMA.get(layer, {})
            if columns:
                schema = {c: schema.get(c, pl.Utf8) for c in columns}
            return pl.DataFrame(schema=schema).lazy()

        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        ds = dt.to_pyarrow_dataset()
        # Polars >= 1.0 has scan_pyarrow_dataset; fall back to read+lazy
        # for older versions.
        scan_fn = getattr(pl, "scan_pyarrow_dataset", None)
        lf = scan_fn(ds) if scan_fn is not None else pl.from_arrow(ds.to_table()).lazy()
        if columns:
            lf = lf.select(columns)
        return lf

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------
    def count_files(self, layer: StorageLayer) -> int:
        """Number of *active* parquet files referenced by the table.

        Files marked as removed by the Delta log are excluded -- they
        remain on disk until vacuum runs but they are not read.
        """
        if not self.exists(layer):
            return 0
        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        try:
            return len(dt.files())
        except Exception:  # pragma: no cover -- defensive
            return 0

    def vacuum(
        self,
        layer: StorageLayer,
        *,
        retention_hours: int = 168,
        dry_run: bool = False,
    ) -> int:
        if not self.exists(layer):
            return 0
        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        try:
            removed = dt.vacuum(
                retention_hours=retention_hours,
                dry_run=dry_run,
                enforce_retention_duration=False,
            )
        except TypeError:  # pragma: no cover -- API moved between versions
            removed = dt.vacuum(retention_hours=retention_hours)
        return len(list(removed)) if removed else 0

    def optimize(
        self,
        layer: StorageLayer,
        *,
        target_size_bytes: int = 256 * 1024 * 1024,
        z_order: list[str] | None = None,
    ) -> int:
        """Compact small Parquet files into bigger ones.

        When ``z_order`` is non-empty, performs Z-Order clustering
        on those columns instead of plain bin-packing. Z-Order
        co-locates similar values in the same files so subsequent
        reads with predicates on those columns can skip 99 % of
        the table.

        Returns the number of *resulting* compacted files.
        """
        if not self.exists(layer):
            return 0
        from deltalake import DeltaTable

        dt = DeltaTable(self._path(layer), storage_options=self._opts)
        before = self.count_files(layer)

        # Filter Z-Order columns to those that actually exist (defensive
        # against schema drift across versions).
        if z_order:
            present = {f.name for f in dt.schema().fields}
            z_order = [c for c in z_order if c in present]

        try:
            if z_order:
                try:
                    dt.optimize.z_order(z_order, target_size=target_size_bytes)
                except TypeError:
                    dt.optimize.z_order(z_order)
                logger.info("Z-Order on %s by %s", layer.value, z_order)
            else:
                try:
                    dt.optimize.compact(target_size=target_size_bytes)
                except TypeError:
                    dt.optimize.compact()
        except Exception as e:  # pragma: no cover -- defensive
            logger.debug("optimize on %s failed: %r", layer.value, e)
            return before

        dt.update_incremental()
        after = self.count_files(layer)
        logger.info(
            "Compaction on %s: %d files -> %d files",
            layer.value,
            before,
            after,
        )
        return after

    # ------------------------------------------------------------------
    # Checkpoint helpers (used by sinks via the Pipeline)
    # ------------------------------------------------------------------
    def read_checkpoint(self, sink_name: str) -> int:
        """Return the last synced Delta version for ``sink_name`` (-1 if never)."""
        try:
            with open_uri(self.checkpoint_uri(sink_name), "r", self._opts) as fh:
                payload = json.load(fh)
            return int(payload.get("version", -1))
        except FileNotFoundError:
            return -1
        except Exception as e:  # pragma: no cover -- defensive
            logger.warning("Could not read checkpoint for %s: %r", sink_name, e)
            return -1

    def write_checkpoint(self, sink_name: str, version: int) -> None:
        payload = json.dumps({"version": version})
        with open_uri(self.checkpoint_uri(sink_name), "w", self._opts) as fh:
            fh.write(payload)


# ---------------------------------------------------------------------------
# Tiny URI-aware open() shim for checkpoint files.
# We deliberately keep this minimal -- only local-file and adlfs / s3fs / gcsfs
# style URIs supported via fsspec when available.
# ---------------------------------------------------------------------------
def open_uri(uri: str, mode: str, options: dict[str, Any]):  # type: ignore[no-untyped-def]
    """Open a URI for reading or writing text content.

    Falls back to plain ``open()`` for ``file://`` and bare paths.
    Uses :mod:`fsspec` when present for cloud URIs.
    """
    if uri.startswith("file://") or "://" not in uri:
        path = uri.removeprefix("file://")
        import os

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return open(path, mode, encoding="utf-8")

    try:
        import fsspec
    except ImportError as e:  # pragma: no cover -- only triggers on cloud URIs
        raise ImportError(
            "Reading/writing checkpoints on cloud storage requires fsspec. "
            "Install with: pip install fsspec"
        ) from e

    fs, path = fsspec.core.url_to_fs(uri, **(options or {}))
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    return fs.open(path, mode)
