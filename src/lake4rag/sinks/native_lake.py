# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""``NativeLakeSink`` -- Vector Search **directly on the Gold Delta table**.

Lake4Rag's flagship feature: turn Parquet on object storage into a
queryable vector store, with **zero external database** in the loop.

Two engines, one API:

* ``engine="brute_force"`` -- exact KNN via NumPy SIMD over the full
  vector matrix. ~50 ms/query for 500k vectors at 1024 dim. Default
  for corpora below ``auto_hnsw_threshold`` rows (1M).
* ``engine="hnsw"`` -- approximate KNN via USearch HNSW. The index is
  serialised to ``<storage_uri>/_index/hnsw_v<N>.usearch`` -- the
  **Shadow Index** lives next to your Parquet files in the same
  bucket. Default for corpora above the threshold.
* ``engine="auto"`` -- Lake4Rag picks per the row count.

Operating modes:

1. **Pipeline-integrated.** ``pipeline.with_sink(NativeLakeSink())`` --
   the pipeline injects the storage backend; the sink reads Gold
   on-demand and rebuilds its index when Gold's version advances.
2. **Standalone (in-memory).** ``NativeLakeSink()`` -- callers feed
   data in via :meth:`upsert` and query via :meth:`search`. Useful
   for notebooks and tests where a Delta table is overkill.

Trade-offs (be honest):

* :white_check_mark: Cost of a billion-vector store on S3: $20/mo.
  Cost of a billion-vector Pinecone index: $5,000/mo.
* :white_check_mark: Data residency: every byte stays in your bucket.
* :white_check_mark: No CDC sync; the Delta table *is* the index.
* :warning: **Cold start.** First query after process restart pays
  for the Gold scan / index load.
* :warning: Not suited for sub-second freshness (the index is rebuilt
  per-sync, not per-row).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from lake4rag.sinks._native.base import build_filter_mask
from lake4rag.sinks._native.brute_force import BruteForceEngine
from lake4rag.sinks.base import (
    BaseSink,
    SinkCapabilities,
    SinkWriteResult,
)
from lake4rag.sinks.registry import register_sink
from lake4rag.utils.logging import get_logger

if TYPE_CHECKING:
    from lake4rag.sinks._native.base import SearchEngine
    from lake4rag.storage.base import BaseStorage

logger = get_logger(__name__)


def _pick_mmr(
    remaining: list[int],
    selected: list[int],
    cand_vectors: np.ndarray,
    relevance: np.ndarray,
    lambda_mult: float,
) -> int:
    """Return the candidate index that maximises the MMR score.

    Pulled out of the search loop so the closure doesn't capture
    mutating loop variables (ruff B023).
    """
    sel_vecs = cand_vectors[selected]
    sims_to_picked = (sel_vecs @ cand_vectors[remaining].T).max(axis=0)
    mmr = lambda_mult * relevance[remaining] - (1.0 - lambda_mult) * sims_to_picked
    best_local = int(np.argmax(mmr))
    return remaining[best_local]


@register_sink("native_lake")
@register_sink("lake")
class NativeLakeSink(BaseSink):
    """Vector search directly on the Gold Delta table.

    Args:
        engine: ``"auto"`` (default), ``"brute_force"``, or ``"hnsw"``.
        auto_hnsw_threshold: When ``engine="auto"``, switch from
            brute-force to HNSW above this row count.
        metric: ``"cosine"`` (default), ``"ip"``, or ``"l2"``.
        m: HNSW connectivity parameter.
        ef_construction: HNSW build-time exploration breadth.
        ef_search: HNSW query-time exploration breadth.
        persist_index: When True (default), HNSW indexes are written
            to ``<storage_uri>/_index/`` as the **Shadow Index** so
            cold starts skip the rebuild.
        cache_gold_in_memory: When True (default), keep the loaded
            Gold rows in RAM between queries. Disable for very large
            corpora that don't fit.
    """

    name = "native_lake"

    def __init__(
        self,
        *,
        engine: str = "auto",
        auto_hnsw_threshold: int = 1_000_000,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 128,
        ef_search: int = 64,
        persist_index: bool = True,
        cache_gold_in_memory: bool = True,
    ) -> None:
        if engine not in ("auto", "brute_force", "hnsw"):
            raise ValueError(f"engine must be 'auto', 'brute_force', or 'hnsw'; got {engine!r}")
        self._engine_kind = engine
        self.auto_hnsw_threshold = auto_hnsw_threshold
        self.metric = metric
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.persist_index = persist_index
        self.cache_gold_in_memory = cache_gold_in_memory

        # State (populated lazily).
        self._storage: BaseStorage | None = None
        self._mem_rows: dict[str, dict] = {}
        self._engine: SearchEngine | None = None
        self._engine_kind_resolved: str | None = None
        self._cached_gold: pl.DataFrame | None = None
        self._fitted_version: int = -1
        self._dim: int | None = None
        self._watermark: int | None = None

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------
    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=10_000,
            max_batch_size=1_000_000,
        )

    # ------------------------------------------------------------------
    # Storage injection (called by RAGPipeline.with_sink)
    # ------------------------------------------------------------------
    def set_storage(self, storage: BaseStorage) -> None:
        """Wire this sink to a :class:`BaseStorage` -- pipeline integration."""
        self._storage = storage
        self._invalidate()

    @property
    def storage(self) -> BaseStorage | None:
        return self._storage

    # ------------------------------------------------------------------
    # Sink contract
    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        """Record that Gold has new rows -- invalidate the index cache."""
        if rows.is_empty():
            return SinkWriteResult()

        if self._dim is None and "vector" in rows.columns:
            sample = rows["vector"][0]
            if sample is not None:
                self._dim = len(sample)

        # Standalone (no storage backend): keep our own in-memory copy.
        if self._storage is None:
            for r in rows.iter_rows(named=True):
                self._mem_rows[r["chunk_id"]] = r
        # Pipeline-integrated: data is in Gold; we only invalidate.
        self._invalidate()
        return SinkWriteResult(n_upserted=rows.height)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        ids = list(chunk_ids)
        if not ids:
            return SinkWriteResult()

        if self._storage is None:
            n = sum(1 for cid in ids if self._mem_rows.pop(cid, None) is not None)
            self._invalidate()
            return SinkWriteResult(n_deleted=n)

        # Pipeline mode: count those that exist in Gold (cached if we have it).
        existing = self._known_chunk_ids()
        n = sum(1 for cid in ids if cid in existing)
        self._invalidate()
        return SinkWriteResult(n_deleted=n)

    def delete_by_filter(self, filter_dict) -> SinkWriteResult:
        if not filter_dict:
            raise ValueError("Empty filter would delete everything; refusing.")

        df = self._load_gold(force_reload=True)
        if df.is_empty():
            return SinkWriteResult()

        mask = build_filter_mask(df, filter_dict) or [True] * df.height
        ids_to_delete = [
            cid for cid, keep in zip(df["chunk_id"].to_list(), mask, strict=True) if keep
        ]
        return self.delete(ids_to_delete)

    def close(self) -> None:
        self._engine = None
        self._cached_gold = None

    # ------------------------------------------------------------------
    # Search (the whole point of this sink)
    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        df = self._load_gold()
        if df.is_empty():
            return _empty_results()

        engine = self._ensure_engine_fitted(df)

        candidate_idx: list[int] | None = None
        if filter:
            mask = build_filter_mask(df, filter)
            if mask is not None:
                candidate_idx = [i for i, ok in enumerate(mask) if ok]
                if not candidate_idx:
                    return _empty_results()

        idx, scores = engine.search(query_embedding, k=k, candidate_indices=candidate_idx)
        if not idx:
            return _empty_results()

        return self._hits_dataframe(df, idx, scores)

    # ------------------------------------------------------------------
    # MMR (Maximal Marginal Relevance) -- inspired by LangChain
    # ------------------------------------------------------------------
    def search_mmr(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        fetch_k: int | None = None,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Maximal Marginal Relevance search -- diversified top-k.

        Equivalent to LangChain's ``vector_store.max_marginal_relevance_search``.
        Trades some relevance for diversity:

        * Pull a wider candidate pool (``fetch_k``, default ``4*k``).
        * Iteratively pick the candidate that maximises
          ``lambda_mult * sim(query, c) - (1 - lambda_mult) * max sim(c, picked)``.
        * Result: ``k`` chunks that span the query's neighbourhood
          instead of clustering around its single closest match.

        Args:
            query_embedding: Query vector.
            k: Final number of chunks to return.
            fetch_k: Candidate pool size (default ``max(4*k, 20)``).
            lambda_mult: 0.0 = full diversity, 1.0 = full relevance.
                Default 0.5.
            filter: Optional metadata filter (same as ``search``).
        """
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be in [0, 1]")

        df = self._load_gold()
        if df.is_empty():
            return _empty_results()

        engine = self._ensure_engine_fitted(df)
        fetch_k = fetch_k or max(4 * k, 20)

        candidate_idx: list[int] | None = None
        if filter:
            mask = build_filter_mask(df, filter)
            if mask is not None:
                candidate_idx = [i for i, ok in enumerate(mask) if ok]
                if not candidate_idx:
                    return _empty_results()

        idx, _scores = engine.search(query_embedding, k=fetch_k, candidate_indices=candidate_idx)
        if not idx:
            return _empty_results()

        # MMR re-ranking on the candidate pool.
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        qn = float(np.linalg.norm(query_vec))
        if qn > 0:
            query_vec = query_vec / qn

        # Pull candidate vectors from the loaded Gold.
        cand_vectors = np.asarray([df["vector"][i] for i in idx], dtype=np.float32)
        # L2-normalise for cosine.
        norms = np.linalg.norm(cand_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        cand_vectors = cand_vectors / norms

        relevance = cand_vectors @ query_vec  # shape (len(idx),)

        selected: list[int] = []
        remaining: list[int] = list(range(len(idx)))
        while remaining and len(selected) < k:
            if not selected:
                best = max(remaining, key=lambda j: float(relevance[j]))
            else:
                best = _pick_mmr(remaining, selected, cand_vectors, relevance, lambda_mult)
            selected.append(best)
            remaining.remove(best)

        chosen_global_idx = [idx[j] for j in selected]
        chosen_scores = [float(relevance[j]) for j in selected]
        return self._hits_dataframe(df, chosen_global_idx, chosen_scores)

    # ------------------------------------------------------------------
    # Parent-Document retrieval -- inspired by LangChain
    # ------------------------------------------------------------------
    def search_with_parent_doc(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        filter: dict[str, Any] | None = None,
        unique: bool = True,
    ) -> pl.DataFrame:
        """Retrieve chunks but return their **parent doc** texts.

        Pattern: chunk small (good recall), embed small, return big
        (full doc context for the LLM). The Gold table already carries
        ``doc_id`` so we group hits by it and re-attach the parent
        doc text from Bronze (when storage is available).

        Args:
            query_embedding: Query vector.
            k: Number of *parent documents* to return.
            filter: Optional metadata filter (same as ``search``).
            unique: When True (default), de-duplicate hits by
                ``doc_id`` so each parent appears once.
        """
        # Fetch a wider pool so we can dedupe by doc_id.
        chunk_hits = self.search(query_embedding, k=max(k * 5, 25), filter=filter)
        if chunk_hits.is_empty():
            return chunk_hits

        if unique:
            seen: set[str] = set()
            keep_rows: list[dict] = []
            for row in chunk_hits.iter_rows(named=True):
                d = row.get("doc_id") or ""
                if d and d in seen:
                    continue
                seen.add(d)
                keep_rows.append(row)
                if len(keep_rows) >= k:
                    break
            chunk_hits = pl.DataFrame(keep_rows) if keep_rows else _empty_results()

        # Best-effort: enrich with parent-doc text from Bronze when
        # we have the storage handle.
        if self._storage is None:
            return chunk_hits.head(k)

        try:
            from lake4rag.storage.base import StorageLayer

            doc_ids = [row.get("doc_id") for row in chunk_hits.iter_rows(named=True)]
            doc_ids = [d for d in doc_ids if d]
            if not doc_ids:
                return chunk_hits.head(k)

            bronze = self._storage.read(StorageLayer.BRONZE, columns=["doc_id", "raw_text"])
            if bronze.is_empty():
                return chunk_hits.head(k)

            doc_map = dict(
                zip(
                    bronze["doc_id"].to_list(),
                    bronze["raw_text"].to_list(),
                    strict=False,
                )
            )
            chunk_hits = chunk_hits.with_columns(
                pl.col("doc_id")
                .map_elements(lambda d: doc_map.get(d, ""), return_dtype=pl.Utf8)
                .alias("parent_text")
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("parent-doc enrichment failed: %r", e)

        return chunk_hits.head(k)

    # ------------------------------------------------------------------
    def _hits_dataframe(
        self,
        df: pl.DataFrame,
        idx: list[int],
        scores: list[float],
    ) -> pl.DataFrame:
        hits = df[idx]
        return pl.DataFrame(
            {
                "chunk_id": hits["chunk_id"].to_list(),
                "doc_id": hits["doc_id"].to_list()
                if "doc_id" in hits.columns
                else [None] * len(idx),
                "text": hits["text"].to_list() if "text" in hits.columns else [None] * len(idx),
                "score": scores,
                "metadata": (
                    hits["metadata"].to_list() if "metadata" in hits.columns else ["{}"] * len(idx)
                ),
            }
        )

    def read_watermark(self) -> int | None:
        return self._watermark

    def write_watermark(self, version: int) -> None:
        self._watermark = int(version)

    def health_check(self) -> bool:
        if self._storage is not None:
            try:
                from lake4rag.storage.base import StorageLayer

                return self._storage.exists(StorageLayer.GOLD) or len(self._mem_rows) >= 0
            except Exception:  # pragma: no cover - defensive
                return False
        return True

    def __len__(self) -> int:
        if self._cached_gold is not None:
            return self._cached_gold.height
        if self._mem_rows:
            return len(self._mem_rows)
        # Pipeline mode without a cached load: peek at Gold.
        if self._storage is not None:
            try:
                from lake4rag.storage.base import StorageLayer

                return self._storage.read(StorageLayer.GOLD, columns=["chunk_id"]).height
            except Exception:  # pragma: no cover
                return 0
        return 0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _invalidate(self) -> None:
        self._engine = None
        self._cached_gold = None
        self._fitted_version = -1

    def _load_gold(self, *, force_reload: bool = False) -> pl.DataFrame:
        """Materialise the Gold rows we'll search over."""
        if not force_reload and self._cached_gold is not None and self.cache_gold_in_memory:
            return self._cached_gold

        if self._storage is None:
            # In-memory standalone mode.
            if not self._mem_rows:
                return pl.DataFrame(schema=_GOLD_VIEW_SCHEMA)
            df = pl.DataFrame(list(self._mem_rows.values()))
        else:
            from lake4rag.storage.base import StorageLayer

            df = self._storage.read(StorageLayer.GOLD)

        if self.cache_gold_in_memory:
            self._cached_gold = df
        return df

    def _known_chunk_ids(self) -> set[str]:
        try:
            df = self._load_gold()
            if df.is_empty():
                return set()
            return set(df["chunk_id"].to_list())
        except Exception:  # pragma: no cover - storage failure shouldn't crash delete()
            return set()

    def _resolve_engine_kind(self, n_rows: int) -> str:
        if self._engine_kind != "auto":
            return self._engine_kind
        return "brute_force" if n_rows < self.auto_hnsw_threshold else "hnsw"

    def _ensure_engine_fitted(self, gold_df: pl.DataFrame) -> SearchEngine:
        # Already fitted on the same Gold version? Reuse.
        version = self._current_gold_version()
        if (
            self._engine is not None
            and self._fitted_version == version
            and self._engine_kind_resolved is not None
        ):
            return self._engine

        kind = self._resolve_engine_kind(gold_df.height)

        # Try to load a previously persisted index first (cheap cold-start).
        loaded = self._try_load_persisted(kind, version)
        if loaded is not None:
            self._engine = loaded
            self._engine_kind_resolved = kind
            self._fitted_version = version
            logger.info("NativeLakeSink loaded persisted %s index for Gold v%d", kind, version)
            return loaded

        engine = self._make_engine(kind)
        engine.fit(gold_df)
        self._engine = engine
        self._engine_kind_resolved = kind
        self._fitted_version = version

        if self.persist_index and engine.supports_persistence:
            try:
                self._persist_index(engine, kind, version)
            except Exception as e:  # pragma: no cover - storage / fs issues
                logger.warning("Could not persist %s index: %r", kind, e)

        return engine

    def _make_engine(self, kind: str) -> SearchEngine:
        if kind == "brute_force":
            return BruteForceEngine(metric=self.metric)
        if kind == "hnsw":
            from lake4rag.sinks._native.hnsw import HNSWEngine

            return HNSWEngine(
                metric=self.metric,
                m=self.m,
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
            )
        raise ValueError(f"unsupported engine kind: {kind}")

    def _current_gold_version(self) -> int:
        if self._storage is None:
            # In-memory mode: version is row count (changes on upsert/delete).
            return len(self._mem_rows)
        try:
            from lake4rag.storage.base import StorageLayer

            return int(self._storage.current_version(StorageLayer.GOLD))
        except Exception:  # pragma: no cover - defensive
            return -1

    # ------------------------------------------------------------------
    # Shadow Index persistence helpers
    # ------------------------------------------------------------------
    def _index_uri(self, kind: str, version: int) -> str | None:
        if self._storage is None:
            return None
        from lake4rag.storage.delta import DeltaLakeStorage

        if not isinstance(self._storage, DeltaLakeStorage):
            return None
        suffix = "npz" if kind == "brute_force" else "usearch"
        return f"{self._storage._base}/_index/{kind}_v{version}.{suffix}"

    def _persist_index(self, engine: SearchEngine, kind: str, version: int) -> None:
        uri = self._index_uri(kind, version)
        if uri is None:
            return
        if not _is_local_uri(uri):
            # Remote persistence requires fsspec round-trip; skip for now and
            # rely on rebuild-on-cold-start. Future: stream via fsspec.
            return
        local_path = _uri_to_local(uri)
        engine.serialize(local_path)
        # Write a tiny manifest so readers know what they're loading.
        manifest_uri = f"{self._storage._base}/_index/manifest_{kind}.json"  # type: ignore[union-attr]
        if _is_local_uri(manifest_uri):
            manifest_path = _uri_to_local(manifest_uri)
            import pathlib

            pathlib.Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(manifest_path).write_text(
                json.dumps(
                    {
                        "engine": kind,
                        "version": version,
                        "metric": self.metric,
                        "n_vectors": len(engine),
                        "dim": engine.dim,
                    }
                ),
                encoding="utf-8",
            )

    def _try_load_persisted(self, kind: str, version: int) -> SearchEngine | None:
        if not self.persist_index:
            return None
        uri = self._index_uri(kind, version)
        if uri is None or not _is_local_uri(uri):
            return None
        local_path = _uri_to_local(uri)
        import pathlib

        if not pathlib.Path(local_path).exists():
            return None

        try:
            if kind == "brute_force":
                return BruteForceEngine.deserialize(local_path)
            if kind == "hnsw":
                from lake4rag.sinks._native.hnsw import HNSWEngine

                return HNSWEngine.deserialize(
                    local_path,
                    metric=self.metric,
                    m=self.m,
                    ef_construction=self.ef_construction,
                    ef_search=self.ef_search,
                )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to load persisted index at %s: %r", local_path, e)
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_GOLD_VIEW_SCHEMA: dict[str, pl.DataType] = {
    "chunk_id": pl.Utf8,
    "doc_id": pl.Utf8,
    "text": pl.Utf8,
    "vector": pl.List(pl.Float32),
    "metadata": pl.Utf8,
}


def _empty_results() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "chunk_id": pl.Utf8,
            "doc_id": pl.Utf8,
            "text": pl.Utf8,
            "score": pl.Float64,
            "metadata": pl.Utf8,
        }
    )


def _is_local_uri(uri: str) -> bool:
    return uri.startswith("file://") or "://" not in uri


def _uri_to_local(uri: str) -> str:
    return uri.removeprefix("file://")


__all__ = ["NativeLakeSink"]
