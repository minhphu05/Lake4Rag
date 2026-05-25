# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Lightweight PDF parser based on `PyMuPDF <https://github.com/pymupdf/PyMuPDF>`_.

This is intentionally the *minimum* viable PDF support -- text only, no
layout reconstruction, no OCR. It exists so the framework works
out-of-the-box on simple PDFs. Production users with messy layouts,
scanned invoices, multi-column journals, etc. should write a custom
:class:`BaseParser` (e.g. backed by ``docling`` or ``unstructured``).
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from lake4rag.parsers.base import BaseParser


class FastPDFParser(BaseParser):
    """Extract plain text from a PDF using PyMuPDF (``fitz``).

    Args:
        join_pages_with: Separator inserted between pages.
        skip_blank_pages: Drop pages whose extracted text is empty.

    Raises:
        ImportError: if PyMuPDF is not installed (use the
            ``lake4rag[pdf]`` extra).
    """

    name = "fast_pdf"
    EXTENSIONS: tuple[str, ...] = (".pdf",)

    def __init__(
        self,
        *,
        join_pages_with: str = "\n\n",
        skip_blank_pages: bool = True,
    ) -> None:
        try:
            import fitz  # noqa: F401  -- importability check
        except ImportError as e:
            raise ImportError(
                "FastPDFParser requires PyMuPDF. Install with: pip install 'lake4rag[pdf]'"
            ) from e

        self.join_pages_with = join_pages_with
        self.skip_blank_pages = skip_blank_pages

    def supports(self, file_path: str) -> bool:
        return os.path.splitext(file_path)[1].lower() in self.EXTENSIONS

    def parse(self, file_path: str) -> pl.DataFrame:
        import fitz

        path = Path(file_path)
        pages: list[str] = []
        with fitz.open(file_path) as doc:
            page_count = doc.page_count
            for page in doc:
                txt = page.get_text("text") or ""
                if self.skip_blank_pages and not txt.strip():
                    continue
                pages.append(txt)

        text = self.join_pages_with.join(pages)
        meta = {
            "parser": self.name,
            "page_count": page_count,
            "kept_pages": len(pages),
            "size_bytes": path.stat().st_size,
            "ext": "pdf",
        }

        df = pl.DataFrame(
            {
                "doc_id": [str(path)],
                "raw_text": [text],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)
