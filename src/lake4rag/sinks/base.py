# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract sink contract.

The sink layer is intentionally narrow: ``ensure_schema``, ``upsert``,
``delete``, ``close`` -- four required methods, plus an optional
``delete_by_filter``, ``health_check``, and ``search``. The Pipeline's
:class:`SinkRunner` feeds them with Change Data Feed events from Gold,
so a sink never has to think about diffs itself.

Sinks declare their **capabilities** (native upsert? native filter
delete? recommended batch size?) so the planner can pick the cheapest
path without per-backend ``if`` ladders.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl


# ---------------------------------------------------------------------------
# Exception hierarchy (sink retry policy reads these)
# ---------------------------------------------------------------------------
class SinkError(RuntimeError):
    """Base exception for every sink failure."""


class TransientSinkError(SinkError):
    """Retryable failure (rate limit, transient network)."""


class FatalSinkError(SinkError):
    """Non-retryable failure (auth, schema mismatch, quota exceeded)."""


# ---------------------------------------------------------------------------
# Capabilities + per-call statistics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SinkCapabilities:
    """Runtime feature flags so the planner can pick the cheapest path."""

    native_upsert: bool = True
    native_delete_by_id: bool = True
    native_delete_by_filter: bool = False
    native_hybrid_search: bool = False
    nested_metadata: bool = False
    server_side_embedding: bool = False
    max_batch_size: int = 1_000
    recommended_batch_size: int = 500


@dataclass
class SinkStats:
    """What a sink reports back from each operation."""

    rows_in: int = 0
    rows_written: int = 0
    rows_deleted: int = 0
    failures: int = 0
    bytes_written: int = 0
    elapsed_ms: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)

    def merge(self, other: SinkStats) -> None:
        self.rows_in += other.rows_in
        self.rows_written += other.rows_written
        self.rows_deleted += other.rows_deleted
        self.failures += other.failures
        self.bytes_written += other.bytes_written
        self.elapsed_ms += other.elapsed_ms
        for k, v in other.extras.items():
            self.extras[k] = self.extras.get(k, 0) + v if isinstance(v, (int, float)) else v


@dataclass
class SinkWriteResult:
    """Outcome of one sink write operation (back-compat alias / shorthand)."""

    n_upserted: int = 0
    n_deleted: int = 0


# ---------------------------------------------------------------------------
# The ABC
# ---------------------------------------------------------------------------
class BaseSink(ABC):
    """Push Gold rows into a target vector database."""

    name: str = "base"

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities()

    # ------------------------------------------------------------------
    # Required methods
    # ------------------------------------------------------------------
    @abstractmethod
    def ensure_schema(self, *, dim: int) -> None:
        """Create / migrate the destination collection if needed."""

    @abstractmethod
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        """Idempotent upsert keyed by ``chunk_id``.

        ``rows`` is a Polars DataFrame conforming to the Gold schema:
        at minimum ``chunk_id``, ``text``, ``vector``.
        """

    @abstractmethod
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        """Hard-delete the given chunk_ids."""

    # ------------------------------------------------------------------
    # Optional methods (no-ops by default)
    # ------------------------------------------------------------------
    def delete_by_filter(self, filter_dict: Mapping[str, Any]) -> SinkWriteResult:
        """Delete every record matching the metadata filter.

        Default implementation raises ``NotImplementedError``;
        :class:`SinkRunner` falls back to ``query → delete_by_id``.
        Subclasses with native filter support (Qdrant, MongoDB, pgvector
        JSONB, Milvus, Elasticsearch) should override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement delete_by_filter; "
            "override or call delete(ids=...) explicitly."
        )

    def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Top-k similarity search. Optional -- raises if not implemented.

        Args:
            query_embedding: A vector of the same dimensionality as the
                indexed embeddings.
            k: Maximum number of hits to return.
            filter: Optional metadata filter dict; sinks that don't
                support filtering should raise ``NotImplementedError``
                if a non-empty filter is supplied.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support .search()")

    def health_check(self) -> bool:
        """Return True if the sink is reachable and writable."""
        return True

    # ------------------------------------------------------------------
    # Sink-side watermarking (split-brain / partial-failure protection)
    # ------------------------------------------------------------------
    #
    # Lake4Rag's CDF Syncer needs to remember "what was the last Gold
    # version I successfully delivered to this sink?" so that, after a
    # crash mid-batch, the next run resumes exactly where it left off
    # WITHOUT dropping data and WITHOUT double-inserting.
    #
    # Two storage locations are supported, in priority order:
    #
    # 1. **Sink-side** (preferred) -- the watermark lives inside the
    #    target system itself (a small ``lake4rag_meta`` table /
    #    collection / namespace). This survives loss of the local
    #    storage layer and removes the "two truths" problem.
    # 2. **Storage-side** -- the watermark lives next to the Delta log
    #    as ``<storage_uri>/_checkpoints/sink_<name>.json``. Used as
    #    a fallback when the sink does not implement watermarking.
    #
    # Subclasses that implement watermarking MUST do so atomically
    # together with the corresponding upsert/delete batch (idempotent
    # writes keyed by chunk_id are still required to be safe).
    def read_watermark(self) -> int | None:
        """Return the last committed Gold version, or ``None`` if absent.

        Optional. Default: not implemented; pipeline falls back to
        storage-level checkpoint.
        """
        return None

    def write_watermark(self, version: int) -> None:
        """Persist the latest synced Gold version into the sink itself.

        Optional; the default is a no-op so legacy sinks keep working
        with the storage-side checkpoint.
        """

    def close(self) -> None:
        """Release any underlying client / connection. Should be reentrant."""

    # ------------------------------------------------------------------
    # Context manager sugar
    # ------------------------------------------------------------------
    def __enter__(self) -> BaseSink:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "BaseSink",
    "FatalSinkError",
    "SinkCapabilities",
    "SinkError",
    "SinkStats",
    "SinkWriteResult",
    "TransientSinkError",
]
