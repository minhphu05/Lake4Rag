# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Parser module: pluggable Bring-Your-Own-Parser (BYOP) architecture.

The framework ships several default parsers; everything else is the
user's responsibility (BYOP). The recommended starting point for new
users is :class:`UniversalParser` -- one class that handles every
common document format with sensible defaults and graceful degradation
when optional deps are missing.
"""

from __future__ import annotations

from lake4rag.parsers.auto import AutoParser
from lake4rag.parsers.base import BaseParser
from lake4rag.parsers.text import SimpleTextParser
from lake4rag.parsers.universal import (
    ExtensionHandler,
    HandlerResult,
    UniversalParser,
)

__all__ = [
    "AutoParser",
    "BaseParser",
    "ExtensionHandler",
    "HandlerResult",
    "SimpleTextParser",
    "UniversalParser",
]


def __getattr__(name: str):  # PEP 562: lazy attribute import for optional parsers
    if name == "FastPDFParser":
        from lake4rag.parsers.pdf import FastPDFParser

        return FastPDFParser
    raise AttributeError(f"module 'lake4rag.parsers' has no attribute {name!r}")
