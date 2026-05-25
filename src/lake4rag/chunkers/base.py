# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract base class for all Lake4Rag chunkers.

The chunker is the layer between Bronze (raw text) and Silver (chunks).
Lake4Rag's stance is opinionated:

1. Chunkers are **first-class** -- they are not buried inside a
   "processor"; they have their own ABC, registry, factory, and tests.
2. Chunkers are **Polars-native** -- the canonical entry point is
   :meth:`chunk_dataframe`, returning a DataFrame with the Silver
   schema. A row-by-row :meth:`chunk_text` exists for convenience and
   for users who want to embed Lake4Rag chunkers into their own code.
3. Chunkers are **pluggable** -- bring your own (BYOC, "Bring Your Own
   Chunker"). Implementing a new chunker is a 30-line subclass.

The contract is intentionally tiny so anyone can implement a custom
chunker in an afternoon and get all of Lake4Rag's pipeline machinery
(MERGE-into-Silver, content-hash dedup, cascade deletes, CDF) for free.
"""

from __future__ import annotations

from abc import ABC
from datetime import datetime, timezone
from typing import ClassVar

import polars as pl

from lake4rag.utils.hashing import chunk_id as _chunk_id_helper
from lake4rag.utils.hashing import stable_text_hash
from lake4rag.utils.schemas import SILVER_SCHEMA, validate_schema


class BaseChunker(ABC):
    """Split documents into chunks.

    Subclasses MUST implement either :meth:`chunk_text` (the simple
    path) or :meth:`chunk_dataframe` (the vectorized path).

    The default :meth:`chunk_dataframe` calls :meth:`chunk_text` per
    row via Polars ``map_elements`` -- which is correct for any
    ``chunk_text`` implementation but slower than a true Polars-native
    implementation. Subclasses with a vectorized strategy
    (:class:`FixedSizeChunker`, :class:`MarkdownHeaderChunker`) override
    :meth:`chunk_dataframe` directly.
    """

    name: str = "base"

    OUTPUT_SCHEMA: ClassVar[dict[str, pl.DataType]] = SILVER_SCHEMA

    # ------------------------------------------------------------------
    # The two methods subclasses care about
    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        """Split a single text into chunks.

        Default implementation raises ``NotImplementedError``; subclasses
        must override either this OR :meth:`chunk_dataframe`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement either chunk_text() or chunk_dataframe()."
        )

    def chunk_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "raw_text",
        doc_id_col: str = "doc_id",
    ) -> pl.DataFrame:
        """Vectorized chunking across a Polars DataFrame.

        Args:
            df: A DataFrame with at least ``text_col`` and ``doc_id_col``
                columns. Other columns (e.g. ``content_hash``,
                ``metadata``) are carried through.
            text_col: Name of the column containing raw text.
            doc_id_col: Name of the doc identifier column. Used to
                compute per-doc ``chunk_index`` and to build
                ``chunk_id``.

        Returns:
            A Polars DataFrame conforming to :data:`SILVER_SCHEMA`.
        """
        return self._chunk_dataframe_via_chunk_text(df, text_col=text_col, doc_id_col=doc_id_col)

    # ------------------------------------------------------------------
    # Convenience: validate -> select canonical columns
    # ------------------------------------------------------------------
    def _validate(self, df: pl.DataFrame) -> pl.DataFrame:
        validate_schema(df, self.OUTPUT_SCHEMA, where=f"chunker:{self.name}")
        return df.select(list(self.OUTPUT_SCHEMA.keys()))

    # ------------------------------------------------------------------
    # Default vectorization path used by chunkers that only override
    # `chunk_text`. Subclasses with a true vectorized implementation
    # SHOULD override `chunk_dataframe` directly for speed.
    # ------------------------------------------------------------------
    def _chunk_dataframe_via_chunk_text(
        self,
        df: pl.DataFrame,
        *,
        text_col: str,
        doc_id_col: str,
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

        split_one = self.chunk_text

        with_lists = df.with_columns(
            pl.col(text_col)
            .map_elements(
                lambda t: split_one(t or ""),
                return_dtype=pl.List(pl.Utf8),
            )
            .alias("_chunks")
        )

        if "content_hash" in with_lists.columns:
            with_lists = with_lists.rename({"content_hash": "source_doc_hash"})
        else:
            with_lists = with_lists.with_columns(pl.lit("").alias("source_doc_hash"))

        exploded = (
            with_lists.with_columns(pl.col("_chunks").list.len().alias("_n"))
            .filter(pl.col("_n") > 0)
            .explode("_chunks")
            .with_columns(
                pl.int_range(0, pl.len(), dtype=pl.UInt32).over(doc_id_col).alias("chunk_index")
            )
            .rename({"_chunks": "text"})
        )

        if exploded.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        return _finalise_silver(exploded, doc_id_col=doc_id_col, processor_name=self.name)


def _finalise_silver(
    df: pl.DataFrame,
    *,
    doc_id_col: str,
    processor_name: str,
    metadata_default: str = "{}",
) -> pl.DataFrame:
    """Add the per-chunk derived columns and project to Silver shape.

    Shared helper used by every concrete chunker so the canonical
    Silver columns are computed in exactly one place.
    """
    out = df.with_columns(
        [
            pl.col("text").str.len_chars().cast(pl.UInt32).alias("char_count"),
            pl.col("text").str.split(" ").list.len().cast(pl.UInt32).alias("token_count"),
            pl.col("text")
            .map_elements(stable_text_hash, return_dtype=pl.Utf8)
            .alias("content_hash"),
            pl.lit(datetime.now(tz=timezone.utc)).alias("processed_at"),
            pl.lit(processor_name).alias("processor_name"),
        ]
    )

    if "metadata" not in out.columns:
        out = out.with_columns(pl.lit(metadata_default).alias("metadata"))

    if doc_id_col != "doc_id":
        out = out.rename({doc_id_col: "doc_id"})

    out = out.with_columns(
        pl.struct(["doc_id", "chunk_index"])
        .map_elements(
            lambda s: _chunk_id_helper(str(s["doc_id"]), int(s["chunk_index"])),
            return_dtype=pl.Utf8,
        )
        .alias("chunk_id")
    )

    keep = list(SILVER_SCHEMA.keys())
    for col in keep:
        if col not in out.columns:
            out = out.with_columns(pl.lit(None).alias(col))
    return out.select(keep)


__all__ = ["BaseChunker"]
