# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Exact brute-force KNN engine.

The "small but mighty" engine: load the full vector matrix into NumPy,
compute every dot product on every query, and return the top-k.

Surprising performance: 500k vectors × 1024 dim ≈ 50 ms / query on a
single laptop core thanks to NumPy's BLAS dispatch (which uses AVX-2 /
AVX-512 SIMD on modern CPUs and OpenBLAS / MKL when available).

Pros:

* **Zero approximation.** The score is the *exact* cosine similarity.
* **Zero extra dependencies** beyond NumPy (already in the install).
* **Zero indexing time.** ``fit`` is just an L2 normalisation.

Cons:

* O(N) per query -- not viable above a few million rows.
* Holds every vector in RAM -- not viable for billion-scale corpora.

Use :class:`HNSWEngine` for those cases.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from lake4rag.sinks._native.base import SUPPORTED_METRICS, SearchEngine


class BruteForceEngine(SearchEngine):
    """Exact KNN via NumPy SIMD dot products.

    Args:
        metric: ``"cosine"`` (default), ``"ip"`` (inner product), or
            ``"l2"`` (Euclidean -- converted to a similarity score).
        dtype: NumPy float dtype for the index matrix. ``float32`` is
            the default; ``float16`` halves memory at a small accuracy
            cost.
    """

    name = "brute_force"

    def __init__(
        self,
        *,
        metric: str = "cosine",
        dtype: type = np.float32,
    ) -> None:
        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"metric must be one of {SUPPORTED_METRICS}, got {metric!r}")
        self.metric = metric
        self.dtype = dtype
        self._matrix: np.ndarray | None = None
        self.dim = 0

    # ------------------------------------------------------------------
    def fit(self, gold_df: pl.DataFrame) -> None:
        if gold_df.is_empty() or "vector" not in gold_df.columns:
            self._matrix = np.zeros((0, 0), dtype=self.dtype)
            self.dim = 0
            return

        vectors = gold_df["vector"].to_list()
        # Filter out None / empty rows defensively (rare but possible).
        vectors = [v for v in vectors if v]
        if not vectors:
            self._matrix = np.zeros((0, 0), dtype=self.dtype)
            self.dim = 0
            return

        arr = np.asarray(vectors, dtype=self.dtype)
        if arr.ndim != 2:
            raise ValueError(f"vectors must be a list of equal-length lists; got shape {arr.shape}")

        if self.metric == "cosine":
            arr = _l2_normalize(arr)

        self._matrix = arr
        self.dim = int(arr.shape[1])

    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        *,
        k: int,
        candidate_indices: list[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        if self._matrix is None or self._matrix.size == 0 or k <= 0:
            return [], []

        q = np.asarray(query_vector, dtype=self.dtype)
        if q.shape[-1] != self.dim:
            raise ValueError(f"query dim {q.shape[-1]} does not match index dim {self.dim}")

        if self.metric == "cosine":
            qn = float(np.linalg.norm(q))
            if qn > 0:
                q = q / qn

        if self.metric in {"cosine", "ip"}:
            scores = self._matrix @ q
        else:
            # L2: convert distance to similarity (-distance, higher == nearer).
            diff = self._matrix - q
            scores = -np.linalg.norm(diff, axis=1)

        if candidate_indices is not None:
            mask = np.zeros(len(scores), dtype=bool)
            valid = [i for i in candidate_indices if 0 <= i < len(scores)]
            mask[valid] = True
            scores = np.where(mask, scores, -np.inf)

        n = scores.shape[0]
        if n <= k:
            top_idx = np.argsort(-scores)
        else:
            partial = np.argpartition(-scores, k)[:k]
            top_idx = partial[np.argsort(-scores[partial])]

        valid_mask = np.isfinite(scores[top_idx])
        top_idx = top_idx[valid_mask]
        return top_idx.tolist(), [float(s) for s in scores[top_idx]]

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return 0 if self._matrix is None else int(self._matrix.shape[0])

    # ------------------------------------------------------------------
    # Persistence: write a single .npz file with metric + matrix.
    # ------------------------------------------------------------------
    @property
    def supports_persistence(self) -> bool:
        return True

    def serialize(self, path: str) -> None:
        import pathlib

        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        if self._matrix is None:
            self._matrix = np.zeros((0, 0), dtype=self.dtype)
        np.savez(
            path,
            matrix=self._matrix,
            metric=np.array(self.metric),
            dim=np.array(self.dim, dtype=np.int64),
        )

    @classmethod
    def deserialize(cls, path: str, **_kwargs) -> BruteForceEngine:
        data = np.load(path, allow_pickle=False)
        engine = cls(metric=str(data["metric"]))
        engine._matrix = data["matrix"]
        engine.dim = int(data["dim"])
        return engine


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(arr.dtype, copy=False)


__all__ = ["BruteForceEngine"]
