# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Polars-based processor.

The processor is a *thin orchestrator* between Bronze and Silver. Heavy
lifting (chunking algorithms) lives in :mod:`lake4rag.chunkers`. The
processor adds the cross-cutting concerns:

* Vectorised text normalisation (whitespace collapsing, line ending
  unification) before chunking.
* Schema validation on the way out.
* A clean swap point: any :class:`BaseChunker` subclass plugs in via
  the ``chunker=`` argument; ``strategy=`` is a convenience alias for
  the registry shortcut.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from lake4rag.chunkers import BaseChunker, get_chunker
from lake4rag.processors.base import BaseProcessor
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


class PolarsProcessor(BaseProcessor):
    """Vectorized text cleaner + chunker orchestrator.

    Args:
        chunk_size: Target chunk size, passed to the chunker.
        chunk_overlap: Overlap between consecutive chunks.
        strategy: One of ``"recursive"`` (default), ``"fixed"``,
            ``"token"``, ``"sentence"``, ``"markdown_header"``, or any
            registered chunker alias / dotted path. Ignored when
            ``chunker`` is supplied explicitly.
        normalize_whitespace: Collapse runs of spaces/tabs and trim
            three+ blank lines to two before chunking.
        chunker: Optional pre-built :class:`BaseChunker`. Overrides
            ``strategy`` / ``chunk_size`` / ``chunk_overlap``.
        chunker_options: Extra kwargs forwarded to the registry-built
            chunker (ignored when ``chunker=`` is supplied).
    """

    name = "polars"

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "recursive",
        normalize_whitespace: bool = True,
        chunker: BaseChunker | None = None,
        chunker_options: dict[str, Any] | None = None,
    ) -> None:
        import inspect

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.normalize_whitespace = normalize_whitespace
        if chunker is None:
            # Only forward chunk_size / chunk_overlap to chunkers that accept
            # them (e.g. MarkdownHeaderChunker takes max_depth, not chunk_size).
            opts: dict[str, Any] = {}
            try:
                resolved_cls = get_chunker(strategy).__class__
            except Exception:
                resolved_cls = None
            if resolved_cls is not None:
                params = inspect.signature(resolved_cls.__init__).parameters
                if "chunk_size" in params:
                    opts["chunk_size"] = chunk_size
                if "chunk_overlap" in params:
                    opts["chunk_overlap"] = chunk_overlap
            else:
                opts["chunk_size"] = chunk_size
                opts["chunk_overlap"] = chunk_overlap
            if chunker_options:
                opts.update(chunker_options)
            chunker = get_chunker(strategy, **opts)
        self._chunker: BaseChunker = chunker

    @property
    def chunker(self) -> BaseChunker:
        return self._chunker

    # ------------------------------------------------------------------
    def process(self, bronze_df: pl.DataFrame) -> pl.DataFrame:
        if bronze_df.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        cleaned = self._clean_text(bronze_df)
        chunks = self._chunker.chunk_dataframe(cleaned, text_col="raw_text", doc_id_col="doc_id")
        return self._validate(chunks)

    # ------------------------------------------------------------------
    def _clean_text(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.normalize_whitespace:
            return df

        return df.with_columns(
            pl.col("raw_text")
            .str.replace_all(r"[ \t\r\f\v]+", " ")
            .str.replace_all(r"\n{3,}", "\n\n")
            .str.strip_chars()
            .alias("raw_text")
        )
