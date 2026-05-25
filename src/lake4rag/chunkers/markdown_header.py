# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Markdown-header-aware chunker.

Splits at ``#``, ``##``, ``###`` (configurable depth) header boundaries
and attaches the header path (``"H1 > H2 > H3"``) to each chunk's
``metadata`` so retrieved chunks can show a breadcrumb in citations.

Use this for technical docs, internal wikis, and any content authored
in Markdown -- the structure is the chunker's best friend.
"""

from __future__ import annotations

import json
import re

import polars as pl

from lake4rag.chunkers.base import BaseChunker, _finalise_silver
from lake4rag.chunkers.registry import register_chunker

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@register_chunker("markdown_header")
@register_chunker("markdown")
class MarkdownHeaderChunker(BaseChunker):
    """Split Markdown text at header boundaries.

    Args:
        max_depth: Treat any header up to ``H{max_depth}`` as a chunk
            boundary. Defaults to 3 (so we split on ``#``, ``##``,
            ``###`` but not on deeper levels).
        min_chunk_chars: Drop chunks smaller than this many characters.
        attach_header_path: If True, the resulting chunk's metadata
            JSON gets a ``"header_path"`` key with the breadcrumb.
    """

    name = "markdown_header"

    def __init__(
        self,
        *,
        max_depth: int = 3,
        min_chunk_chars: int = 1,
        attach_header_path: bool = True,
    ) -> None:
        if max_depth < 1 or max_depth > 6:
            raise ValueError("max_depth must be between 1 and 6")
        self.max_depth = max_depth
        self.min_chunk_chars = min_chunk_chars
        self.attach_header_path = attach_header_path

    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        return [c[0] for c in self._split_with_paths(text)]

    def _split_with_paths(self, text: str) -> list[tuple[str, list[str]]]:
        """Return list of (chunk_text, header_path)."""
        if not text:
            return []

        result: list[tuple[str, list[str]]] = []
        path_stack: list[str] = [""] * self.max_depth
        current_chunk: list[str] = []
        current_path: list[str] = []

        for line in text.splitlines(keepends=True):
            m = _HEADER_RE.match(line)
            if m and len(m.group(1)) <= self.max_depth:
                if current_chunk:
                    chunk_str = "".join(current_chunk).strip()
                    if len(chunk_str) >= self.min_chunk_chars:
                        result.append((chunk_str, list(current_path)))
                level = len(m.group(1))
                title = m.group(2).strip()
                path_stack[level - 1] = title
                for i in range(level, self.max_depth):
                    path_stack[i] = ""
                current_path = [p for p in path_stack[:level] if p]
                current_chunk = [line]
            else:
                current_chunk.append(line)

        if current_chunk:
            chunk_str = "".join(current_chunk).strip()
            if len(chunk_str) >= self.min_chunk_chars:
                result.append((chunk_str, list(current_path)))

        return result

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

        if "content_hash" in df.columns:
            df = df.rename({"content_hash": "source_doc_hash"})
        else:
            df = df.with_columns(pl.lit("").alias("source_doc_hash"))

        attach = self.attach_header_path
        splitter = self._split_with_paths

        def _split_with_meta(row: dict[str, object]) -> list[dict[str, str]]:
            text = row.get(text_col) or ""
            base_meta_raw = row.get("metadata") or "{}"
            try:
                base_meta = (
                    json.loads(base_meta_raw)
                    if isinstance(base_meta_raw, str)
                    else dict(base_meta_raw)
                )
            except json.JSONDecodeError:
                base_meta = {"_raw": str(base_meta_raw)}

            pieces = splitter(str(text))
            out: list[dict[str, str]] = []
            for chunk, path in pieces:
                meta = dict(base_meta)
                if attach:
                    meta["header_path"] = " > ".join(path) if path else ""
                out.append({"text": chunk, "metadata": json.dumps(meta, default=str)})
            return out

        cols_to_pass = [text_col, "metadata"] if "metadata" in df.columns else [text_col]
        with_lists = df.with_columns(
            pl.struct(cols_to_pass)
            .map_elements(
                _split_with_meta,
                return_dtype=pl.List(
                    pl.Struct([pl.Field("text", pl.Utf8), pl.Field("metadata", pl.Utf8)])
                ),
            )
            .alias("_chunks")
        )

        # Drop any pre-existing 'metadata' to avoid collision after struct unnest.
        if "metadata" in with_lists.columns:
            with_lists = with_lists.drop("metadata")

        exploded = (
            with_lists.with_columns(pl.col("_chunks").list.len().alias("_n"))
            .filter(pl.col("_n") > 0)
            .explode("_chunks")
            .with_columns(
                pl.col("_chunks").struct.field("text").alias("text"),
                pl.col("_chunks").struct.field("metadata").alias("metadata"),
            )
            .drop(["_chunks", "_n"])
            .with_columns(
                pl.int_range(0, pl.len(), dtype=pl.UInt32).over(doc_id_col).alias("chunk_index")
            )
        )

        if exploded.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        return _finalise_silver(exploded, doc_id_col=doc_id_col, processor_name=self.name)


__all__ = ["MarkdownHeaderChunker"]
