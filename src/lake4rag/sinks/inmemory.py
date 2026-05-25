# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""In-process sink for tests, demos, and notebook prototyping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from lake4rag.sinks.base import (
    BaseSink,
    SinkCapabilities,
    SinkWriteResult,
)
from lake4rag.sinks.registry import register_sink


@register_sink("inmemory")
@register_sink("memory")
class InMemorySink(BaseSink):
    """Keep all vectors in a Python dict; perform brute-force search.

    Perfect for unit tests, smoke tests, and tiny notebook demos.
    Definitely **not** intended for anything resembling production.
    """

    name = "inmemory"

    def __init__(self) -> None:
        self._rows: dict[str, dict] = {}
        self._dim: int | None = None
        self._watermark: int | None = None

    @property
    def capabilities(self) -> SinkCapabilities:
        return SinkCapabilities(
            native_upsert=True,
            native_delete_by_id=True,
            native_delete_by_filter=True,
            nested_metadata=True,
            recommended_batch_size=1_000,
            max_batch_size=100_000,
        )

    # ------------------------------------------------------------------
    def ensure_schema(self, *, dim: int) -> None:
        self._dim = dim

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        if rows.is_empty():
            return SinkWriteResult()
        if self._dim is None and "vector" in rows.columns:
            self._dim = len(rows["vector"][0])
        n = 0
        for row in rows.iter_rows(named=True):
            self._rows[row["chunk_id"]] = row
            n += 1
        return SinkWriteResult(n_upserted=n)

    def delete(self, chunk_ids: Sequence[str]) -> SinkWriteResult:
        n = 0
        for cid in chunk_ids:
            if self._rows.pop(cid, None) is not None:
                n += 1
        return SinkWriteResult(n_deleted=n)

    def delete_by_filter(self, filter_dict) -> SinkWriteResult:
        if not filter_dict:
            raise ValueError("Empty filter would delete everything; refusing.")
        to_delete = []
        for cid, row in self._rows.items():
            if all(row.get(k) == v for k, v in filter_dict.items()):
                to_delete.append(cid)
        return self.delete(to_delete)

    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: list[float],
        *,
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        if not self._rows:
            return pl.DataFrame(
                schema={
                    "chunk_id": pl.Utf8,
                    "doc_id": pl.Utf8,
                    "score": pl.Float64,
                    "text": pl.Utf8,
                }
            )

        scored: list[tuple[str, str, float, str]] = []
        for cid, row in self._rows.items():
            if filter and not all(row.get(k_) == v for k_, v in filter.items()):
                continue
            vec = row.get("vector") or row.get("embedding") or []
            scored.append(
                (
                    cid,
                    row.get("doc_id") or "",
                    _cosine(vec, query_embedding),
                    row.get("text", ""),
                )
            )

        scored.sort(key=lambda x: x[2], reverse=True)
        top = scored[:k]
        return pl.DataFrame(
            {
                "chunk_id": [t[0] for t in top],
                "doc_id": [t[1] for t in top],
                "score": [t[2] for t in top],
                "text": [t[3] for t in top],
            }
        )

    def __len__(self) -> int:
        return len(self._rows)

    def health_check(self) -> bool:
        return True

    def read_watermark(self) -> int | None:
        return self._watermark

    def write_watermark(self, version: int) -> None:
        self._watermark = int(version)


def _cosine(a, b) -> float:  # type: ignore[no-untyped-def]
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        ai = float(a[i])
        bi = float(b[i])
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / ((na**0.5) * (nb**0.5))
