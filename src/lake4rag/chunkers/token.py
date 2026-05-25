# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Token-based sliding-window chunker.

Splits text into chunks of ``chunk_size`` tokens with ``chunk_overlap``
tokens of overlap. Uses ``tiktoken`` (cl100k_base by default) when
available, falling back to a fast whitespace tokeniser otherwise -- so
the chunker remains importable without optional dependencies.

Token-based chunking is the right default whenever your downstream
embedder has a strict token budget (e.g. Voyage / OpenAI 8k or 32k).
"""

from __future__ import annotations

import polars as pl

from lake4rag.chunkers.base import BaseChunker, _finalise_silver
from lake4rag.chunkers.registry import register_chunker


@register_chunker("token")
@register_chunker("token_sliding")
class TokenChunker(BaseChunker):
    """Sliding-window token chunker.

    Args:
        chunk_size: Tokens per chunk.
        chunk_overlap: Tokens of overlap between consecutive chunks.
        encoding_name: Any ``tiktoken`` encoding (``"cl100k_base"`` /
            ``"o200k_base"`` / ...). Ignored when ``tiktoken`` is not
            installed.
    """

    name = "token"

    def __init__(
        self,
        *,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name
        self._enc = self._load_tiktoken()

    @staticmethod
    def _load_tiktoken():  # type: ignore[no-untyped-def]
        try:
            import tiktoken
        except ImportError:
            return None
        return tiktoken

    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        if self._enc is None:
            return self._split_words(text)

        try:
            enc = self._enc.get_encoding(self.encoding_name)
        except Exception:  # pragma: no cover - encoding lookup
            enc = self._enc.get_encoding("cl100k_base")

        tokens = enc.encode(text, disallowed_special=())
        if len(tokens) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        stride = max(1, self.chunk_size - self.chunk_overlap)
        chunks: list[str] = []
        for start in range(0, len(tokens), stride):
            window = tokens[start : start + self.chunk_size]
            if not window:
                break
            chunks.append(enc.decode(window).strip())
            if start + self.chunk_size >= len(tokens):
                break
        return [c for c in chunks if c]

    def _split_words(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= self.chunk_size:
            return [text.strip()]
        stride = max(1, self.chunk_size - self.chunk_overlap)
        chunks: list[str] = []
        for i in range(0, len(words), stride):
            piece = words[i : i + self.chunk_size]
            chunks.append(" ".join(piece))
            if i + self.chunk_size >= len(words):
                break
        return chunks

    # ------------------------------------------------------------------
    # Optimised batch path: encode + decode in a single tiktoken batch
    # call when available (~3x faster than per-doc).
    # ------------------------------------------------------------------
    def chunk_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "raw_text",
        doc_id_col: str = "doc_id",
    ) -> pl.DataFrame:
        if self._enc is None:
            return super().chunk_dataframe(df, text_col=text_col, doc_id_col=doc_id_col)
        if df.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        try:
            enc = self._enc.get_encoding(self.encoding_name)
        except Exception:  # pragma: no cover - encoding lookup
            enc = self._enc.get_encoding("cl100k_base")

        size = self.chunk_size
        stride = max(1, self.chunk_size - self.chunk_overlap)

        if "content_hash" in df.columns:
            df = df.rename({"content_hash": "source_doc_hash"})
        else:
            df = df.with_columns(pl.lit("").alias("source_doc_hash"))

        def _batch(s: pl.Series) -> pl.Series:
            texts = s.to_list()
            token_lists = enc.encode_ordinary_batch([t or "" for t in texts])
            out: list[list[str]] = []
            for tokens in token_lists:
                if len(tokens) <= size:
                    out.append([enc.decode(tokens).strip()] if tokens else [])
                    continue
                doc: list[str] = []
                for i in range(0, len(tokens), stride):
                    win = tokens[i : i + size]
                    if not win:
                        break
                    doc.append(enc.decode(win).strip())
                    if i + size >= len(tokens):
                        break
                out.append([c for c in doc if c])
            return pl.Series("_chunks", out, dtype=pl.List(pl.Utf8))

        with_lists = df.with_columns(
            pl.col(text_col).map_batches(_batch, return_dtype=pl.List(pl.Utf8)).alias("_chunks")
        )

        exploded = (
            with_lists.with_columns(pl.col("_chunks").list.len().alias("_n"))
            .filter(pl.col("_n") > 0)
            .explode("_chunks")
            .with_columns(
                pl.int_range(0, pl.len(), dtype=pl.UInt32).over(doc_id_col).alias("chunk_index")
            )
            .rename({"_chunks": "text"})
            .drop("_n")
        )

        if exploded.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        return _finalise_silver(exploded, doc_id_col=doc_id_col, processor_name=self.name)


__all__ = ["TokenChunker"]
