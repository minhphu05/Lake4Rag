# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Translate Delta CDF events into BaseSink calls.

The runner is the single place that knows about CDF semantics --
sinks themselves never see Delta. It also handles batching to the
sink's recommended size, retry on :class:`TransientSinkError`, and
aggregated :class:`SinkStats` reporting.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import polars as pl

from lake4rag.sinks.base import (
    BaseSink,
    SinkStats,
    TransientSinkError,
)
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


def chunked(df: pl.DataFrame, n: int) -> Iterator[pl.DataFrame]:
    """Yield ``df`` in slices of at most ``n`` rows."""
    if n <= 0:
        yield df
        return
    for start in range(0, df.height, n):
        yield df.slice(start, n)


class SinkRunner:
    """Apply a CDF-shaped DataFrame batch to a sink.

    Args:
        sink: Target :class:`BaseSink` instance.
        max_retries: Retry budget on :class:`TransientSinkError`.
        backoff_base: Initial sleep for exponential backoff.
        op_col: Name of the column carrying ``"INSERT"`` /
            ``"UPDATE"`` / ``"DELETE"`` / ``"insert"`` / ``"update"`` /
            ``"delete"``. Defaults to ``"_op"``.
    """

    def __init__(
        self,
        sink: BaseSink,
        *,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        op_col: str = "_op",
    ) -> None:
        self.sink = sink
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.op_col = op_col

    # ------------------------------------------------------------------
    def apply_cdf(self, df: pl.DataFrame) -> SinkStats:
        """Run the CDF batch through the sink.

        ``df`` must contain the ``op_col`` column (default ``_op``)
        with values in {INSERT, UPDATE, DELETE} (case-insensitive).
        """
        stats = SinkStats()
        if df.is_empty():
            return stats

        if self.op_col not in df.columns:
            raise ValueError(
                f"SinkRunner expected an '{self.op_col}' column but got columns: {df.columns}"
            )

        t0 = time.perf_counter()

        op_norm = df.with_columns(pl.col(self.op_col).str.to_uppercase().alias(self.op_col))
        ins_upd = op_norm.filter(pl.col(self.op_col).is_in(["INSERT", "UPDATE"])).drop(self.op_col)
        deletes = (
            op_norm.filter(pl.col(self.op_col) == "DELETE").select("chunk_id").to_series().to_list()
        )

        if ins_upd.height:
            stats.rows_in += ins_upd.height
            for batch in chunked(ins_upd, self.sink.capabilities.recommended_batch_size):
                res = self._with_retry(self.sink.upsert, batch)
                stats.rows_written += res.n_upserted

        if deletes:
            stats.rows_in += len(deletes)
            res = self._with_retry(self.sink.delete, deletes)
            stats.rows_deleted += res.n_deleted

        stats.elapsed_ms = (time.perf_counter() - t0) * 1_000
        return stats

    # ------------------------------------------------------------------
    def _with_retry(self, fn, arg):
        attempt = 0
        while True:
            try:
                return fn(arg)
            except TransientSinkError as exc:
                attempt += 1
                if attempt > self.max_retries:
                    logger.warning(
                        "Sink %s exhausted retries (%d) on transient error: %r",
                        self.sink.name,
                        self.max_retries,
                        exc,
                    )
                    raise
                wait = self.backoff_base * (2 ** (attempt - 1))
                logger.info(
                    "Sink %s transient error (attempt %d/%d), backoff %.2fs: %r",
                    self.sink.name,
                    attempt,
                    self.max_retries,
                    wait,
                    exc,
                )
                time.sleep(wait)


__all__ = ["SinkRunner", "chunked"]
