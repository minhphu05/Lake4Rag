# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""HNSW engine backed by USearch.

`USearch <https://github.com/unum-cloud/usearch>`_ is a single-file
Rust HNSW implementation with a Python binding. It is the lightest
option that still gives us:

* Sub-millisecond k-NN at billion-scale.
* On-disk serialisation -- the index is a single ``.usearch`` file
  that we drop into ``<storage_uri>/_index/`` next to the Parquet
  files (the **Shadow Index** pattern).
* Multiple distance metrics (Cosine, IP, L2sq) via the same API.

We keep a tiny shim around USearch so the rest of the codebase only
ever sees the :class:`SearchEngine` contract.
"""

from __future__ import annotations

import pathlib

import numpy as np
import polars as pl

from lake4rag.sinks._native.base import SUPPORTED_METRICS, SearchEngine

# USearch metric names (kept as strings so we don't import its enum at
# module import time -- USearch is an optional dep).
_USEARCH_METRIC_NAME = {
    "cosine": "cos",
    "ip": "ip",
    "l2": "l2sq",
}


class HNSWEngine(SearchEngine):
    """Approximate KNN via a USearch HNSW index.

    Args:
        metric: ``"cosine"`` / ``"ip"`` / ``"l2"``.
        m: HNSW ``M`` parameter (default 16). Higher = better recall,
            larger memory.
        ef_construction: Build-time exploration breadth (default 128).
        ef_search: Query-time exploration breadth (default 64). Higher
            = better recall, slower queries.
        dtype: NumPy dtype of the stored vectors. ``float32`` is the
            default; USearch also supports ``float16`` and ``int8``
            quantization for big indexes.
    """

    name = "hnsw"

    def __init__(
        self,
        *,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 128,
        ef_search: int = 64,
        dtype: type = np.float32,
    ) -> None:
        try:
            import usearch  # noqa: F401  -- importability check
        except ImportError as e:
            raise ImportError(
                "HNSWEngine requires USearch. Install with: pip install 'lake4rag[native_lake]'"
            ) from e

        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"metric must be one of {SUPPORTED_METRICS}, got {metric!r}")

        self.metric = metric
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.dtype = dtype
        self._index = None  # type: ignore[assignment]
        self.dim = 0

    # ------------------------------------------------------------------
    def fit(self, gold_df: pl.DataFrame) -> None:
        from usearch.index import Index

        if gold_df.is_empty() or "vector" not in gold_df.columns:
            self._index = None
            self.dim = 0
            return

        vectors = [v for v in gold_df["vector"].to_list() if v]
        if not vectors:
            self._index = None
            self.dim = 0
            return

        arr = np.asarray(vectors, dtype=self.dtype)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a list of equal-length lists; got shape {arr.shape}")
        self.dim = int(arr.shape[1])

        self._index = Index(
            ndim=self.dim,
            metric=_USEARCH_METRIC_NAME[self.metric],
            connectivity=self.m,
            expansion_add=self.ef_construction,
            expansion_search=self.ef_search,
        )
        keys = np.arange(arr.shape[0], dtype=np.int64)
        self._index.add(keys, arr)

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        *,
        k: int,
        candidate_indices: list[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        if self._index is None or len(self._index) == 0 or k <= 0:
            return [], []

        q = np.asarray(query_vector, dtype=self.dtype)
        if q.shape[-1] != self.dim:
            raise ValueError(f"query dim {q.shape[-1]} does not match index dim {self.dim}")
        q = q.reshape(1, -1)

        # When filtering, ask the index for more candidates than k so that
        # we still have k after rejecting the filtered-out rows.
        ask_k = k * 5 if candidate_indices is not None else k
        ask_k = min(ask_k, len(self._index))

        matches = self._index.search(q, ask_k)

        keys, distances = self._unpack_matches(matches)

        # USearch returns distances; convert to "higher == better" similarity.
        if self.metric == "cosine":
            scores_all = [1.0 - float(d) for d in distances]
        elif self.metric == "ip":
            scores_all = [float(d) for d in distances]
        else:  # l2
            scores_all = [-float(d) for d in distances]

        keys_all = [int(k_) for k_ in keys]

        if candidate_indices is None:
            return keys_all[:k], scores_all[:k]

        allow = set(candidate_indices)
        kept_keys: list[int] = []
        kept_scores: list[float] = []
        for kid, score in zip(keys_all, scores_all, strict=True):
            if kid in allow:
                kept_keys.append(kid)
                kept_scores.append(score)
            if len(kept_keys) >= k:
                break
        return kept_keys, kept_scores

    @staticmethod
    def _unpack_matches(matches):  # type: ignore[no-untyped-def]
        """USearch has shipped a few ``Matches`` shapes; normalise here."""
        # Single-query call -> Matches with .keys (1-D), .distances (1-D)
        # OR a BatchMatches (2-D). Also some versions return numpy arrays.
        keys_attr = getattr(matches, "keys", None)
        dists_attr = getattr(matches, "distances", None)

        if keys_attr is not None and dists_attr is not None:
            keys = np.asarray(keys_attr).reshape(-1).tolist()
            distances = np.asarray(dists_attr).reshape(-1).tolist()
            return keys, distances

        # Iterable of Match objects with .key / .distance
        keys = []
        distances = []
        for m in matches:
            keys.append(getattr(m, "key", None))
            distances.append(getattr(m, "distance", 0.0))
        return keys, distances

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return 0 if self._index is None else len(self._index)

    # ------------------------------------------------------------------
    @property
    def supports_persistence(self) -> bool:
        return True

    def serialize(self, path: str) -> None:
        if self._index is None:
            return
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._index.save(str(path))

    @classmethod
    def deserialize(cls, path: str, **kwargs) -> HNSWEngine:
        from usearch.index import Index

        instance = cls(**kwargs)
        instance._index = Index.restore(str(path))
        instance.dim = int(getattr(instance._index, "ndim", 0))
        return instance


__all__ = ["HNSWEngine"]
