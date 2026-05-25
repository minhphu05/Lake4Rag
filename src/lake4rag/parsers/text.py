# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Tiny ``.txt`` / ``.md`` parser using only the standard library."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from lake4rag.parsers.base import BaseParser


class SimpleTextParser(BaseParser):
    """Read a UTF-8 text file (``.txt``, ``.md``) into Bronze.

    No third-party dependency. Falls back to ``latin-1`` if the file is
    not valid UTF-8 so a stray encoding does not crash the whole batch.

    Args:
        encoding: Primary encoding to attempt. Defaults to ``"utf-8"``.
        strict: If True, raise on decoding errors instead of falling
            back to ``latin-1``.
    """

    name = "simple_text"

    EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".markdown", ".rst", ".log")

    def __init__(self, *, encoding: str = "utf-8", strict: bool = False) -> None:
        self.encoding = encoding
        self.strict = strict

    def supports(self, file_path: str) -> bool:
        return os.path.splitext(file_path)[1].lower() in self.EXTENSIONS

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        try:
            text = path.read_text(encoding=self.encoding)
        except UnicodeDecodeError:
            if self.strict:
                raise
            text = path.read_text(encoding="latin-1")

        meta = {
            "parser": self.name,
            "encoding": self.encoding,
            "size_bytes": path.stat().st_size,
            "ext": path.suffix.lstrip("."),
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
