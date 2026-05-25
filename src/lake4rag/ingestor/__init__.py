# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Ingestor module: discovers source files and pushes them into Bronze."""

from __future__ import annotations

from lake4rag.ingestor.base import BaseIngestor, SourceItem
from lake4rag.ingestor.filesystem import FileSystemIngestor

__all__ = [
    "BaseIngestor",
    "FileSystemIngestor",
    "SourceItem",
]
