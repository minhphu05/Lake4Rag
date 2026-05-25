# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Processors: Bronze -> Silver orchestrators.

The processor module is intentionally thin -- it composes a
:class:`lake4rag.chunkers.BaseChunker` with vectorised text
normalisation. For everything chunking-related see
:mod:`lake4rag.chunkers`.
"""

from __future__ import annotations

from lake4rag.processors.base import BaseProcessor
from lake4rag.processors.polars_processor import PolarsProcessor

__all__ = [
    "BaseProcessor",
    "PolarsProcessor",
]
