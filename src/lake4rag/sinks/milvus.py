# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Milvus sink (https://milvus.io/)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl

from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.sinks.registry import register_sink


@register_sink("milvus")
class MilvusSink(BaseSink):
    """Push Gold rows into a Milvus collection.

    Args:
        uri: Milvus connection URI (e.g. ``"http://localhost:19530"`` or
            ``"https://my-cluster.zillizcloud.com"``).
        token: Auth token (Zilliz Cloud).
        collection: Collection name.
        metric_type: ``"COSINE"`` (default), ``"IP"``, or ``"L2"``.
        index_type: ``"IVF_FLAT"`` (default), ``"HNSW"``, ``"AUTOINDEX"``.
    """

    name = "milvus"

    def __init__(
        self,
        *,
        uri: str = "http://localhost:19530",
        token: str | None = None,
        collection: str = "lake4rag_chunks",
        metric_type: str = "COSINE",
        index_type: str = "IVF_FLAT",
    ) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as e:
            raise ImportError(
                "MilvusSink requires the 'milvus' extra. "
                "Install with: pip install 'lake4rag[milvus]'"
            ) from e

        from pymilvus import MilvusClient

        self._client = MilvusClient(uri=uri, token=token or "")
        self._collection = collection
        self._metric = metric_type
        self._index_type = index_type
        self._dim: int | None = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=1_000,
            max_batch_size=16_384,
        )

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        from pymilvus import DataType

        self._dim = dim
        if self._client.has_collection(self._collection):
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=512)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=512)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("model", DataType.VARCHAR, max_length=128)
        schema.add_field("content_hash", DataType.VARCHAR, max_length=128)
        schema.add_field("metadata", DataType.JSON)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type=self._index_type,
            metric_type=self._metric,
            params={"nlist": 128} if self._index_type == "IVF_FLAT" else {},
        )

        self._client.create_collection(
            collection_name=self._collection,
            schema=schema,
            index_params=index_params,
        )

    # ------------------------------------------------------------------
    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()

        if self._dim is None:
            vector_col = "vector" if "vector" in rows.columns else "embedding"
            sample = rows[vector_col][0]
            self.ensure_schema(dim=len(sample))

        records = [self._row_to_record(r) for r in rows.iter_rows(named=True)]
        result = self._client.upsert(collection_name=self._collection, data=records)
        n = (
            int(result.get("upsert_count", len(records)))
            if isinstance(result, dict)
            else len(records)
        )
        return SinkWriteResult(n_upserted=n)

    # ------------------------------------------------------------------
    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        chunk_ids = list(chunk_ids)
        if not chunk_ids:
            return SinkWriteResult()
        ids_expr = ", ".join(f'"{cid}"' for cid in chunk_ids)
        result = self._client.delete(
            collection_name=self._collection,
            filter=f"chunk_id in [{ids_expr}]",
        )
        n = (
            int(result.get("delete_count", len(chunk_ids)))
            if isinstance(result, dict)
            else len(chunk_ids)
        )
        return SinkWriteResult(n_deleted=n)

    # ------------------------------------------------------------------
    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        result = self._client.search(
            collection_name=self._collection,
            data=[query_embedding],
            limit=k,
            output_fields=["chunk_id", "doc_id", "text"],
        )
        rows = result[0] if result else []
        return pl.DataFrame(
            {
                "chunk_id": [r["entity"].get("chunk_id") for r in rows],
                "doc_id": [r["entity"].get("doc_id") for r in rows],
                "text": [r["entity"].get("text") for r in rows],
                "score": [float(r.get("distance", 0.0)) for r in rows],
            }
        )

    # ------------------------------------------------------------------
    # Watermark stored sink-side in a sibling collection.
    # ------------------------------------------------------------------
    @property
    def _meta_collection(self) -> str:
        return f"{self._collection}_meta"

    def _ensure_meta_collection(self) -> None:
        from pymilvus import DataType

        if self._client.has_collection(self._meta_collection):
            return
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("key", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("value", DataType.VARCHAR, max_length=128)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1)
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="FLAT",
            metric_type="COSINE",
        )
        self._client.create_collection(
            collection_name=self._meta_collection,
            schema=schema,
            index_params=index_params,
        )

    def read_watermark(self) -> int | None:
        try:
            self._ensure_meta_collection()
            res = self._client.query(
                collection_name=self._meta_collection,
                filter=f'key == "{self.name}::watermark"',
                output_fields=["value"],
                limit=1,
            )
            if not res:
                return None
            return int(res[0].get("value", -1))
        except Exception:
            return None

    def write_watermark(self, version: int) -> None:
        self._ensure_meta_collection()
        self._client.upsert(
            collection_name=self._meta_collection,
            data=[
                {
                    "key": f"{self.name}::watermark",
                    "value": str(int(version)),
                    "vector": [0.0],
                }
            ],
        )

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_record(r):  # type: ignore[no-untyped-def]
        meta = r.get("metadata") or "{}"
        try:
            meta_obj = json.loads(meta) if isinstance(meta, str) else meta
        except json.JSONDecodeError:
            meta_obj = {"_raw": meta}
        return {
            "chunk_id": r["chunk_id"],
            "doc_id": r.get("doc_id") or "",
            "text": r.get("text") or "",
            "embedding": list(r.get("vector") or r.get("embedding") or []),
            "model": r.get("model") or "",
            "content_hash": r.get("content_hash") or "",
            "metadata": meta_obj,
        }
