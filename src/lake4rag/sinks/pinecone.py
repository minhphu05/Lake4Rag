# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Pinecone sink (https://www.pinecone.io/)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl

from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.sinks.registry import register_sink


@register_sink("pinecone")
class PineconeSink(BaseSink):
    """Push Gold rows into a Pinecone serverless index.

    Args:
        api_key: Pinecone API key. Defaults to ``$PINECONE_API_KEY``.
        index_name: Index name. Created on first :meth:`ensure_schema`.
        cloud: Cloud provider for serverless creation (``"aws"`` /
            ``"gcp"`` / ``"azure"``).
        region: Region (e.g. ``"us-east-1"``).
        metric: ``"cosine"`` / ``"dotproduct"`` / ``"euclidean"``.
        namespace: Optional namespace within the index.
    """

    name = "pinecone"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        index_name: str = "lake4rag-chunks",
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "cosine",
        namespace: str = "",
    ) -> None:
        try:
            import pinecone  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "PineconeSink requires the 'pinecone' extra. "
                "Install with: pip install 'lake4rag[pinecone]'"
            ) from e

        import os

        from pinecone import Pinecone

        api_key = api_key or os.environ.get("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("Pinecone API key not provided.")

        self._pc = Pinecone(api_key=api_key)
        self._index_name = index_name
        self._cloud = cloud
        self._region = region
        self._metric = metric
        self._namespace = namespace
        self._dim: int | None = None
        self._index = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=False,
            recommended_batch_size=100,
            max_batch_size=100,
        )

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        from pinecone import ServerlessSpec

        self._dim = dim
        existing = {idx["name"] for idx in self._pc.list_indexes()}
        if self._index_name not in existing:
            self._pc.create_index(
                name=self._index_name,
                dimension=dim,
                metric=self._metric,
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
            )
        self._index = self._pc.Index(self._index_name)

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        if self._index is None:
            vector_col = "vector" if "vector" in rows.columns else "embedding"
            sample = rows[vector_col][0]
            self.ensure_schema(dim=len(sample))

        vectors = []
        for r in rows.iter_rows(named=True):
            meta = r.get("metadata") or "{}"
            try:
                meta_obj = json.loads(meta) if isinstance(meta, str) else meta
            except json.JSONDecodeError:
                meta_obj = {"_raw": meta}
            vectors.append(
                {
                    "id": r["chunk_id"],
                    "values": list(r.get("vector") or r.get("embedding") or []),
                    "metadata": {
                        "doc_id": r.get("doc_id"),
                        "text": r.get("text"),
                        "model": r.get("model"),
                        "content_hash": r.get("content_hash"),
                        **{f"meta_{k}": v for k, v in meta_obj.items()},
                    },
                }
            )

        # Pinecone caps each upsert at 100 vectors; chunk if needed.
        n = 0
        for i in range(0, len(vectors), 100):
            batch = vectors[i : i + 100]
            self._index.upsert(vectors=batch, namespace=self._namespace)
            n += len(batch)
        return SinkWriteResult(n_upserted=n)

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        chunk_ids = list(chunk_ids)
        if not chunk_ids or self._index is None:
            return SinkWriteResult()
        # Pinecone delete-by-id: chunk if huge.
        n = 0
        for i in range(0, len(chunk_ids), 1000):
            batch = chunk_ids[i : i + 1000]
            self._index.delete(ids=batch, namespace=self._namespace)
            n += len(batch)
        return SinkWriteResult(n_deleted=n)

    # ------------------------------------------------------------------
    # Watermark stored sink-side as a sentinel vector in the
    # `__lake4rag_meta__` namespace (so it never collides with data).
    # ------------------------------------------------------------------
    @property
    def _meta_namespace(self) -> str:
        return "__lake4rag_meta__"

    def _meta_id(self) -> str:
        return f"watermark::{self.name}"

    def read_watermark(self) -> int | None:
        if self._index is None:
            return None
        try:
            result = self._index.fetch(ids=[self._meta_id()], namespace=self._meta_namespace)
            vectors = (
                result.get("vectors", {})
                if isinstance(result, dict)
                else getattr(result, "vectors", {})
            )
            entry = vectors.get(self._meta_id())
            if entry is None:
                return None
            meta = (
                entry.get("metadata", {})
                if isinstance(entry, dict)
                else getattr(entry, "metadata", {}) or {}
            )
            return int(meta.get("value", -1))
        except Exception:
            return None

    def write_watermark(self, version: int) -> None:
        import contextlib

        if self._index is None:
            # Need a dim before we can write -- skip silently.
            return
        with contextlib.suppress(Exception):
            self._index.upsert(
                vectors=[
                    {
                        "id": self._meta_id(),
                        "values": [0.0] * (self._dim or 1),
                        "metadata": {"sink_name": self.name, "value": int(version)},
                    }
                ],
                namespace=self._meta_namespace,
            )

    # ------------------------------------------------------------------
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        if self._index is None:
            raise RuntimeError("Pinecone index is not initialised; call ensure_schema first.")
        result = self._index.query(
            vector=query_embedding,
            top_k=k,
            include_metadata=True,
            namespace=self._namespace,
        )
        matches = result.get("matches", []) if isinstance(result, dict) else result.matches  # type: ignore[union-attr]
        return pl.DataFrame(
            {
                "chunk_id": [m["id"] for m in matches],
                "doc_id": [m["metadata"].get("doc_id") for m in matches],
                "text": [m["metadata"].get("text") for m in matches],
                "score": [float(m["score"]) for m in matches],
            }
        )
