# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""MongoDB Atlas Vector Search sink.

Best for projects that already live in MongoDB and need rich metadata
filtering. Lake4Rag stores each chunk as a single document keyed by
``chunk_id``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import polars as pl

from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.sinks.registry import register_sink
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


@register_sink("mongodb")
@register_sink("mongo")
class MongoVectorSink(BaseSink):
    """Push Gold rows into a MongoDB collection.

    Args:
        connection_string: Mongo URI, e.g.
            ``"mongodb+srv://user:pwd@cluster.mongodb.net"``.
        database: Database name.
        collection: Collection name.
        index_name: Atlas Vector Search index name. Lake4Rag does NOT
            create the index automatically (the API requires Atlas-side
            permissions); we only assume one already exists with the
            embedding field set to ``"embedding"`` and the dimension
            matching the embedder's output.
    """

    name = "mongodb"

    def __init__(
        self,
        *,
        connection_string: str,
        database: str,
        collection: str,
        index_name: str = "vector_index",
    ) -> None:
        try:
            import pymongo  # noqa: F401  -- importability check
        except ImportError as e:
            raise ImportError(
                "MongoVectorSink requires the 'mongodb' extra. "
                "Install with: pip install 'lake4rag[mongodb]'"
            ) from e

        from pymongo import MongoClient

        self._client = MongoClient(connection_string)
        self._coll = self._client[database][collection]
        self._meta = self._client[database]["lake4rag_meta"]
        self._index = index_name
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
        self._dim = dim
        self._coll.create_index("chunk_id", unique=True)
        self._coll.create_index("doc_id")

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()

        from pymongo import UpdateOne

        ops = []
        for r in rows.iter_rows(named=True):
            doc = self._row_to_doc(r)
            ops.append(UpdateOne({"chunk_id": doc["chunk_id"]}, {"$set": doc}, upsert=True))

        result = self._coll.bulk_write(ops, ordered=False)
        return SinkWriteResult(
            n_upserted=int((result.upserted_count or 0) + (result.modified_count or 0))
        )

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        ids = list(chunk_ids)
        if not ids:
            return SinkWriteResult()
        result = self._coll.delete_many({"chunk_id": {"$in": ids}})
        return SinkWriteResult(n_deleted=int(result.deleted_count or 0))

    def delete_by_filter(self, filter_dict) -> SinkWriteResult:
        if not filter_dict:
            raise ValueError("Empty filter would delete all rows.")
        mongo_filter = {f"metadata.{k}": v for k, v in filter_dict.items()}
        result = self._coll.delete_many(mongo_filter)
        return SinkWriteResult(n_deleted=int(result.deleted_count or 0))

    # ------------------------------------------------------------------
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": self._index,
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": max(k * 10, 100),
                    "limit": k,
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "chunk_id": 1,
                    "doc_id": 1,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        rows = list(self._coll.aggregate(pipeline))
        return pl.DataFrame(
            {
                "chunk_id": [r.get("chunk_id") for r in rows],
                "doc_id": [r.get("doc_id") for r in rows],
                "text": [r.get("text") for r in rows],
                "score": [float(r.get("score", 0.0)) for r in rows],
            }
        )

    # ------------------------------------------------------------------
    def read_watermark(self) -> int | None:
        try:
            doc = self._meta.find_one({"sink_name": self.name, "key": "watermark"})
            if doc is None:
                return None
            return int(doc["value"])
        except Exception:
            return None

    def write_watermark(self, version: int) -> None:
        self._meta.update_one(
            {"sink_name": self.name, "key": "watermark"},
            {"$set": {"value": str(int(version))}},
            upsert=True,
        )

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_doc(r: dict[str, Any]) -> dict[str, Any]:
        meta = r.get("metadata") or "{}"
        if isinstance(meta, str):
            try:
                meta_obj = json.loads(meta)
            except json.JSONDecodeError:
                meta_obj = {"_raw": meta}
        else:
            meta_obj = meta
        return {
            "chunk_id": r["chunk_id"],
            "doc_id": r.get("doc_id"),
            "text": r.get("text"),
            "embedding": list(r.get("vector") or r.get("embedding") or []),
            "model": r.get("model"),
            "content_hash": r.get("content_hash"),
            "embedded_at": r.get("embedded_at"),
            "metadata": meta_obj,
        }
