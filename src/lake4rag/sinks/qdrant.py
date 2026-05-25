# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Qdrant sink (https://qdrant.tech/)."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence

import polars as pl

from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.sinks.registry import register_sink


@register_sink("qdrant")
class QdrantSink(BaseSink):
    """Push Gold rows into a Qdrant collection.

    Args:
        url: Base URL of the Qdrant cluster, e.g.
            ``"http://localhost:6333"`` or
            ``"https://my-cluster.qdrant.io"``.
        api_key: Optional API key (Qdrant Cloud).
        collection: Collection name (created on first call to
            :meth:`ensure_schema`).
        distance: One of ``"Cosine"`` (default), ``"Dot"``, ``"Euclid"``.
    """

    name = "qdrant"

    def __init__(
        self,
        *,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        collection: str = "lake4rag_chunks",
        distance: str = "Cosine",
    ) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as e:
            raise ImportError(
                "QdrantSink requires the 'qdrant' extra. "
                "Install with: pip install 'lake4rag[qdrant]'"
            ) from e

        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=url, api_key=api_key)
        self._collection = collection
        self._distance = distance
        self._dim: int | None = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=500,
            max_batch_size=10_000,
        )

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        from qdrant_client.http import models as qm

        self._dim = dim
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qm.VectorParams(size=dim, distance=qm.Distance[self._distance.upper()]),
        )
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="doc_id",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="chunk_id",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()

        from qdrant_client.http import models as qm

        if self._dim is None:
            vector_col = "vector" if "vector" in rows.columns else "embedding"
            sample = rows[vector_col][0]
            self.ensure_schema(dim=len(sample))

        points = []
        for r in rows.iter_rows(named=True):
            meta = r.get("metadata") or "{}"
            try:
                meta_obj = json.loads(meta) if isinstance(meta, str) else meta
            except json.JSONDecodeError:
                meta_obj = {"_raw": meta}
            payload = {
                "chunk_id": r["chunk_id"],
                "doc_id": r.get("doc_id"),
                "text": r.get("text"),
                "model": r.get("model"),
                "content_hash": r.get("content_hash"),
                "metadata": meta_obj,
            }
            points.append(
                qm.PointStruct(
                    id=_chunk_id_to_uuid(r["chunk_id"]),
                    vector=list(r.get("vector") or r.get("embedding") or []),
                    payload=payload,
                )
            )

        self._client.upsert(collection_name=self._collection, points=points, wait=True)
        return SinkWriteResult(n_upserted=len(points))

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        chunk_ids = list(chunk_ids)
        if not chunk_ids:
            return SinkWriteResult()
        from qdrant_client.http import models as qm

        ids = [_chunk_id_to_uuid(cid) for cid in chunk_ids]
        self._client.delete(
            collection_name=self._collection,
            points_selector=qm.PointIdsList(points=ids),
            wait=True,
        )
        return SinkWriteResult(n_deleted=len(ids))

    # ------------------------------------------------------------------
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        result = self._client.search(
            collection_name=self._collection,
            query_vector=query_embedding,
            limit=k,
        )
        return pl.DataFrame(
            {
                "chunk_id": [hit.payload.get("chunk_id") for hit in result],
                "doc_id": [hit.payload.get("doc_id") for hit in result],
                "text": [hit.payload.get("text") for hit in result],
                "score": [float(hit.score) for hit in result],
            }
        )

    # ------------------------------------------------------------------
    # Watermark stored sink-side in a tiny `lake4rag_meta` collection.
    # ------------------------------------------------------------------
    @property
    def _meta_collection(self) -> str:
        return f"{self._collection}_meta"

    def _ensure_meta_collection(self) -> None:
        from qdrant_client.http import models as qm

        existing = {c.name for c in self._client.get_collections().collections}
        if self._meta_collection in existing:
            return
        # Tiny dummy 1-d vector; we only use payload for the watermark.
        self._client.create_collection(
            collection_name=self._meta_collection,
            vectors_config=qm.VectorParams(size=1, distance=qm.Distance.COSINE),
        )

    def read_watermark(self) -> int | None:
        try:
            self._ensure_meta_collection()
            point_id = _chunk_id_to_uuid(f"{self.name}::watermark")
            results = self._client.retrieve(
                collection_name=self._meta_collection,
                ids=[point_id],
                with_payload=True,
                with_vectors=False,
            )
            if not results:
                return None
            return int(results[0].payload.get("value", -1))
        except Exception:
            return None

    def write_watermark(self, version: int) -> None:
        from qdrant_client.http import models as qm

        self._ensure_meta_collection()
        point_id = _chunk_id_to_uuid(f"{self.name}::watermark")
        self._client.upsert(
            collection_name=self._meta_collection,
            points=[
                qm.PointStruct(
                    id=point_id,
                    vector=[0.0],
                    payload={"sink_name": self.name, "key": "watermark", "value": int(version)},
                )
            ],
            wait=True,
        )

    def close(self) -> None:
        self._client.close()


def _chunk_id_to_uuid(chunk_id: str) -> str:
    """Map our string ``chunk_id`` to a deterministic UUIDv5.

    Qdrant requires either int or UUID point IDs, but Lake4Rag's
    ``chunk_id`` is a free-form string. We hash it into a UUIDv5 in a
    fixed namespace so the mapping is stable across runs.
    """
    namespace = uuid.UUID(int=int(hashlib.sha1(b"lake4rag").hexdigest()[:32], 16))
    return str(uuid.uuid5(namespace, chunk_id))
