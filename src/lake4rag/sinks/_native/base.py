# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract search-engine contract for :class:`NativeLakeSink`."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import polars as pl

# Acceptable values for the `metric` argument across all engines.
SUPPORTED_METRICS: tuple[str, ...] = ("cosine", "ip", "l2")


class SearchEngine(ABC):
    """Tiny contract every native search engine implements.

    Engines are stateful: ``fit()`` ingests a Gold-shaped DataFrame
    once, then ``search()`` is called repeatedly. Engines may also
    serialise themselves to a single binary file via :meth:`serialize`
    / :meth:`deserialize`.
    """

    name: str = "base"
    metric: str = "cosine"
    dim: int = 0

    @abstractmethod
    def fit(self, gold_df: pl.DataFrame) -> None:
        """Index every row of ``gold_df``.

        ``gold_df`` MUST contain a ``vector`` column of ``List[Float32]``;
        all other columns are carried by the caller (NativeLakeSink) for
        result hydration.
        """

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        *,
        k: int,
        candidate_indices: list[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        """Top-``k`` over the previously fitted matrix.

        ``candidate_indices`` lets callers restrict the search to a
        pre-filtered subset (Polars filter is the cheap path; the
        engine just respects it).

        Returns ``(row_indices, similarity_scores)``. Higher score is
        better for every metric (engines must convert distance to
        similarity if the underlying index uses distance).
        """

    # ------------------------------------------------------------------
    # Optional: persistence (Shadow Indexing). Engines that do not
    # support disk persistence should leave the defaults alone --
    # NativeLakeSink falls back to rebuilding from Gold.
    # ------------------------------------------------------------------
    @property
    def supports_persistence(self) -> bool:
        return False

    def serialize(self, path: str) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support persistence")

    @classmethod
    def deserialize(cls, path: str, **kwargs: Any) -> SearchEngine:
        raise NotImplementedError(f"{cls.__name__} does not support persistence")

    @abstractmethod
    def __len__(self) -> int:
        """Number of vectors currently indexed."""


# ---------------------------------------------------------------------------
# Polars-vectorised filter helper -- shared by every engine.
# ---------------------------------------------------------------------------
def build_filter_mask(
    gold_df: pl.DataFrame,
    filter_dict: dict[str, Any] | None,
) -> list[bool] | None:
    """Translate a user filter dict into a row-aligned boolean mask.

    The filter is matched against:

    1. Direct Gold columns (``doc_id``, ``model``, ``content_hash``, ...)
       when the key matches a column name.
    2. Otherwise, against the JSON-decoded ``metadata`` column.

    Returns ``None`` when no filter is supplied (caller skips masking).
    """
    if not filter_dict or gold_df.is_empty():
        return None

    direct_keys = [k for k in filter_dict if k in gold_df.columns]
    metadata_keys = [k for k in filter_dict if k not in gold_df.columns]

    # 1) Direct column equality (vectorised over Polars).
    direct_expr: pl.Expr | None = None
    for key in direct_keys:
        cmp = pl.col(key) == filter_dict[key]
        direct_expr = cmp if direct_expr is None else direct_expr & cmp

    # 2) Metadata JSON equality (per-row Python decode, but only if needed).
    metadata_mask: list[bool] | None = None
    if metadata_keys and "metadata" in gold_df.columns:
        metadata_mask = []
        for raw in gold_df["metadata"].to_list():
            try:
                meta = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except (json.JSONDecodeError, TypeError):
                meta = {}
            metadata_mask.append(all(meta.get(k) == filter_dict[k] for k in metadata_keys))
    elif metadata_keys:
        # User asked to filter on a metadata key but Gold has no metadata col;
        # treat as no match.
        metadata_mask = [False] * gold_df.height

    if direct_expr is not None:
        direct_mask = gold_df.select(direct_expr.alias("_m"))["_m"].to_list()
    else:
        direct_mask = [True] * gold_df.height

    if metadata_mask is None:
        return direct_mask
    return [a and b for a, b in zip(direct_mask, metadata_mask, strict=True)]


__all__ = ["SUPPORTED_METRICS", "SearchEngine", "build_filter_mask"]
