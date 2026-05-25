# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Fixed-size sliding-window chunker.

The simplest possible chunker: walk a fixed window across each
document and emit one chunk per window. Implemented entirely with
Polars vectorized ops (``pl.int_ranges``, ``str.slice``, ``explode``)
so it parallelizes across documents on every CPU core.

Use cases:

* Smoke tests / benchmarks (deterministic, dependency-free).
* Pre-tokenised text where you already trust the chunk size.
* Comparison baseline for fancier chunkers.

For real RAG corpora prefer :class:`RecursiveCharacterChunker` -- it
respects sentence/paragraph boundaries.
"""

from __future__ import annotations

import polars as pl

from lake4rag.chunkers.base import BaseChunker, _finalise_silver
from lake4rag.chunkers.registry import register_chunker


@register_chunker("fixed")
@register_chunker("fixed_size")
class FixedSizeChunker(BaseChunker):
    """Sliding-window character chunker, fully Polars-vectorized.

    Args:
        chunk_size: Characters per chunk.
        chunk_overlap: Characters that overlap between consecutive
            chunks. Must be ``< chunk_size``.
    """

    name = "fixed"

    def __init__(self, *, chunk_size: int = 512, chunk_overlap: int = 0) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        size = self.chunk_size
        stride = size - self.chunk_overlap
        if len(text) <= size:
            return [text]
        chunks: list[str] = []
        for start in range(0, len(text), stride):
            piece = text[start : start + size]
            if not piece:
                break
            chunks.append(piece)
            if start + size >= len(text):
                break
        return chunks

    # ------------------------------------------------------------------
    def chunk_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "raw_text",
        doc_id_col: str = "doc_id",
    ) -> pl.DataFrame:
        if df.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)
        if text_col not in df.columns:
            raise ValueError(
                f"chunker:{self.name}: column {text_col!r} not in DataFrame {df.columns}"
            )
        if doc_id_col not in df.columns:
            raise ValueError(
                f"chunker:{self.name}: column {doc_id_col!r} not in DataFrame {df.columns}"
            )

        size = self.chunk_size
        stride = size - self.chunk_overlap

        # Carry the parent Bronze content_hash through as `source_doc_hash`.
        if "content_hash" in df.columns:
            df = df.rename({"content_hash": "source_doc_hash"})
        else:
            df = df.with_columns(pl.lit("").alias("source_doc_hash"))

        df = df.with_columns(
            pl.col(text_col).str.len_chars().cast(pl.UInt64).alias("_n_chars")
        ).with_columns(
            pl.when(pl.col("_n_chars") <= size)
            .then(pl.lit(1, dtype=pl.UInt64))
            .otherwise(((pl.col("_n_chars") - 1) // stride) + 1)
            .alias("_n_chunks")
        )

        # Build a list-of-offsets per row using int_ranges.
        df = df.with_columns(
            pl.int_ranges(0, pl.col("_n_chunks") * stride, step=stride).alias("_offsets")
        )

        exploded = (
            df.explode("_offsets")
            .with_columns(pl.col(text_col).str.slice(pl.col("_offsets"), size).alias("text"))
            .filter(pl.col("text").is_not_null() & (pl.col("text").str.len_chars() > 0))
            .with_columns(
                pl.int_range(0, pl.len(), dtype=pl.UInt32).over(doc_id_col).alias("chunk_index")
            )
            .drop(["_offsets", "_n_chars", "_n_chunks"])
        )

        if exploded.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        return _finalise_silver(exploded, doc_id_col=doc_id_col, processor_name=self.name)


__all__ = ["FixedSizeChunker"]
