# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""HTML-header-aware chunker.

Mirrors :class:`MarkdownHeaderChunker` for HTML: splits at ``<h1>`` /
``<h2>`` / ``<h3>`` (configurable depth) header boundaries, attaches
the header path (``"Page Title > Section A > Subsection"``) to each
chunk's ``metadata`` so retrieved chunks can show breadcrumbs in
citations.

Inspired by LangChain's ``HTMLHeaderTextSplitter``. Lake4Rag's
implementation is *streaming-friendly* (uses BeautifulSoup when
available, stdlib :mod:`html.parser` as fallback) and integrates with
the rest of the chunker stack -- the per-DataFrame path is fully
vectorised over Polars rows.
"""

from __future__ import annotations

import json
import re

import polars as pl

from lake4rag.chunkers.base import BaseChunker, _finalise_silver
from lake4rag.chunkers.registry import register_chunker

_HEADER_TAG_RE = re.compile(r"^h([1-6])$", re.IGNORECASE)


@register_chunker("html_header")
@register_chunker("html")
class HTMLHeaderChunker(BaseChunker):
    """Split HTML at header boundaries, attaching the breadcrumb to metadata.

    Args:
        max_depth: Treat any header up to ``H{max_depth}`` as a chunk
            boundary (default 3 -- splits on h1/h2/h3 only).
        min_chunk_chars: Drop chunks smaller than this many characters.
        attach_header_path: When True (default), each chunk's metadata
            JSON gets a ``"header_path"`` key containing the
            ``"H1 > H2 > H3"`` breadcrumb.
    """

    name = "html_header"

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
        """Return [(chunk_text, header_path_list)] in document order."""
        if not text:
            return []

        # Try BeautifulSoup first (preferred), fall back to stdlib parser.
        try:
            return self._split_with_bs4(text)
        except ImportError:
            return self._split_with_stdlib(text)

    # ------------------------------------------------------------------
    # BeautifulSoup path (preferred)
    # ------------------------------------------------------------------
    def _split_with_bs4(self, text: str) -> list[tuple[str, list[str]]]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        # Walk the body in document order; whenever we cross an h1/h2/h3
        # boundary, close the current chunk and open a new one with the
        # updated breadcrumb.
        body = soup.body if soup.body is not None else soup
        elements = list(body.descendants)

        result: list[tuple[str, list[str]]] = []
        path_stack: list[str] = [""] * self.max_depth
        current: list[str] = []
        current_path: list[str] = []

        def _flush():
            if not current:
                return
            txt = " ".join(s.strip() for s in current if s.strip()).strip()
            if len(txt) >= self.min_chunk_chars:
                result.append((txt, list(current_path)))
            current.clear()

        for elem in elements:
            tag_name = getattr(elem, "name", None)
            if tag_name is None:
                # NavigableString
                s = str(elem)
                if s.strip():
                    current.append(s)
                continue

            # Skip elements whose ancestors we'll iterate through anyway.
            if tag_name and _HEADER_TAG_RE.match(tag_name):
                level = int(_HEADER_TAG_RE.match(tag_name).group(1))
                if level > self.max_depth:
                    continue
                _flush()
                title = elem.get_text(strip=True)
                path_stack[level - 1] = title
                for i in range(level, self.max_depth):
                    path_stack[i] = ""
                current_path = [p for p in path_stack[:level] if p]
                current.append(title)

        _flush()
        return result

    # ------------------------------------------------------------------
    # Stdlib fallback path (when bs4 isn't installed)
    # ------------------------------------------------------------------
    def _split_with_stdlib(self, text: str) -> list[tuple[str, list[str]]]:
        from html.parser import HTMLParser

        max_depth = self.max_depth
        min_chunk = self.min_chunk_chars

        class _Stripper(HTMLParser):
            SKIP_TAGS = {"script", "style", "noscript"}

            def __init__(self):
                super().__init__()
                self.path_stack: list[str] = [""] * max_depth
                self.current: list[str] = []
                self.current_path: list[str] = []
                self.results: list[tuple[str, list[str]]] = []
                self._in_header_level: int | None = None
                self._in_header_buf: list[str] = []
                self._skip_depth = 0

            def _flush(self):
                if not self.current:
                    return
                txt = " ".join(s.strip() for s in self.current if s.strip()).strip()
                if len(txt) >= min_chunk:
                    self.results.append((txt, list(self.current_path)))
                self.current = []

            def handle_starttag(self, tag, attrs):
                if tag.lower() in self.SKIP_TAGS:
                    self._skip_depth += 1
                    return
                m = _HEADER_TAG_RE.match(tag)
                if m:
                    level = int(m.group(1))
                    if level <= max_depth:
                        self._flush()
                        self._in_header_level = level
                        self._in_header_buf = []

            def handle_endtag(self, tag):
                if tag.lower() in self.SKIP_TAGS and self._skip_depth > 0:
                    self._skip_depth -= 1
                    return
                m = _HEADER_TAG_RE.match(tag)
                if m and self._in_header_level is not None:
                    level = self._in_header_level
                    title = "".join(self._in_header_buf).strip()
                    self.path_stack[level - 1] = title
                    for i in range(level, max_depth):
                        self.path_stack[i] = ""
                    self.current_path = [p for p in self.path_stack[:level] if p]
                    if title:
                        self.current.append(title)
                    self._in_header_level = None
                    self._in_header_buf = []

            def handle_data(self, data):
                if self._skip_depth > 0:
                    return
                if self._in_header_level is not None:
                    self._in_header_buf.append(data)
                elif data.strip():
                    self.current.append(data)

        parser = _Stripper()
        parser.feed(text)
        parser._flush()
        return parser.results

    # ------------------------------------------------------------------
    # Polars-vectorised DataFrame path (mirrors MarkdownHeaderChunker)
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


__all__ = ["HTMLHeaderChunker"]
