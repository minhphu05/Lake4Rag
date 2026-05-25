# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""The :class:`BaseParser` contract -- the heart of Lake4Rag's
"Bring Your Own Parser" (BYOP) story.

Lake4Rag deliberately does **not** ship deep PDF / DOCX / OCR support.
Instead, parsers obey a tiny contract: take a URI, return a 3-column
Polars DataFrame with raw text and metadata. Whatever heavy library you
choose -- PyMuPDF, ``docling``, ``unstructured``, AWS Textract, custom
LLM-based extraction -- stays in *your* dependency tree, not ours.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import polars as pl

from lake4rag.utils.schemas import PARSER_OUTPUT_SCHEMA, validate_schema


class BaseParser(ABC):
    """Abstract base class for all parsers.

    Concrete subclasses MUST implement :meth:`parse` and return a
    Polars DataFrame conforming to :data:`OUTPUT_SCHEMA`.

    Example:
        >>> from lake4rag.parsers import BaseParser
        >>> import polars as pl
        >>>
        >>> class HelloParser(BaseParser):
        ...     name = "hello"
        ...     def parse(self, file_path: str) -> pl.DataFrame:
        ...         return pl.DataFrame(
        ...             {
        ...                 "doc_id": [file_path],
        ...                 "raw_text": ["hello world"],
        ...                 "metadata": [self._encode_meta({"parser": self.name})],
        ...             },
        ...             schema=self.OUTPUT_SCHEMA,
        ...         )
    """

    name: str = "base"

    OUTPUT_SCHEMA: ClassVar[dict[str, pl.DataType]] = PARSER_OUTPUT_SCHEMA

    @abstractmethod
    def parse(self, file_path: str) -> pl.DataFrame:
        """Read ``file_path`` and return a parsed DataFrame.

        Args:
            file_path: Local filesystem path or a URI understood by the
                concrete subclass (e.g. ``s3://...``).

        Returns:
            A Polars DataFrame with columns ``doc_id``, ``raw_text``,
            ``metadata``. ``metadata`` is JSON-encoded.
        """

    def supports(self, file_path: str) -> bool:
        """Whether this parser claims ``file_path``.

        Used by :class:`AutoParser` to dispatch by file extension.
        Subclasses may override for richer logic (magic numbers, etc.).
        """
        return True

    # ------------------------------------------------------------------
    # Helpers (use freely from subclasses)
    # ------------------------------------------------------------------
    @staticmethod
    def _encode_meta(meta: dict[str, Any] | None) -> str:
        """Serialise a metadata dict to canonical JSON."""
        if not meta:
            return "{}"
        return json.dumps(meta, sort_keys=True, default=str, ensure_ascii=False)

    def _validate(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate a returned DataFrame and select the canonical columns."""
        validate_schema(df, self.OUTPUT_SCHEMA, where=f"parser:{self.name}")
        return df.select(list(self.OUTPUT_SCHEMA.keys()))
