# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Default dispatcher that picks a parser by file extension."""

from __future__ import annotations

import polars as pl

from lake4rag.parsers.base import BaseParser
from lake4rag.parsers.text import SimpleTextParser
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


class AutoParser(BaseParser):
    """Pick a parser per file based on extension.

    Args:
        parsers: Ordered list of parsers to try. Defaults to
            ``[SimpleTextParser(), FastPDFParser()]`` if PyMuPDF is
            installed, otherwise just ``[SimpleTextParser()]``.
        skip_unsupported: If True, files whose extension nobody
            claims are skipped (an empty DataFrame is returned).
            If False, raise ``ValueError``.
    """

    name = "auto"

    def __init__(
        self,
        parsers: list[BaseParser] | None = None,
        *,
        skip_unsupported: bool = True,
        use_universal_fallback: bool = True,
    ) -> None:
        """Args:
        parsers: Ordered list of parsers to dispatch to. If
            ``None``, the chain is
            ``[SimpleTextParser(), FastPDFParser()?, UniversalParser()]``.
        skip_unsupported: When True, files no parser claims are
            logged + skipped; when False, raises ``ValueError``.
        use_universal_fallback: When True (default), append a
            :class:`UniversalParser` as the last fallback so any
            file extension is handled out of the box.
        """
        if parsers is None:
            parsers = [SimpleTextParser()]
            try:
                from lake4rag.parsers.pdf import FastPDFParser

                parsers.append(FastPDFParser())
            except ImportError:
                logger.debug(
                    "PyMuPDF not installed; AutoParser will skip PDFs. "
                    "Install with: pip install 'lake4rag[pdf]'"
                )
            if use_universal_fallback:
                from lake4rag.parsers.universal import UniversalParser

                parsers.append(UniversalParser())
        self._parsers = parsers
        self._skip_unsupported = skip_unsupported

    def parse(self, file_path: str) -> pl.DataFrame:
        for p in self._parsers:
            if p.supports(file_path):
                return p.parse(file_path)

        msg = f"No parser registered for {file_path!r}."
        if self._skip_unsupported:
            logger.warning("%s -- skipping.", msg)
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)
        raise ValueError(msg)
