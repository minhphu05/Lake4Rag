# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Filesystem ingestor.

Walks a local directory (or any fsspec-compatible URI) and yields one
:class:`SourceItem` per matching file. Glob-style ``include`` / ``exclude``
patterns are supported.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from fnmatch import fnmatch
from pathlib import Path

from lake4rag.ingestor.base import BaseIngestor, SourceItem
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


class FileSystemIngestor(BaseIngestor):
    """Recursively discover files under a directory tree.

    Args:
        include: Glob patterns to keep (matched against the file name).
            Defaults to ``["*.txt", "*.md", "*.pdf"]``.
        exclude: Glob patterns to drop. Always applied **after**
            ``include``.
        recursive: Whether to descend into subdirectories.
        follow_symlinks: Whether to follow symbolic links.
    """

    name = "filesystem"

    DEFAULT_INCLUDE: tuple[str, ...] = ("*.txt", "*.md", "*.pdf")

    def __init__(
        self,
        *,
        include: list[str] | tuple[str, ...] | None = None,
        exclude: list[str] | tuple[str, ...] | None = None,
        recursive: bool = True,
        follow_symlinks: bool = False,
    ) -> None:
        self.include = tuple(include) if include else self.DEFAULT_INCLUDE
        self.exclude = tuple(exclude) if exclude else ()
        self.recursive = recursive
        self.follow_symlinks = follow_symlinks

    def discover(self, source: str) -> Iterable[SourceItem]:
        if "://" in source and not source.startswith("file://"):
            yield from self._discover_fsspec(source)
            return

        local_root = Path(source.removeprefix("file://")).expanduser().resolve()
        if not local_root.exists():
            logger.warning("Ingestor source does not exist: %s", local_root)
            return

        if local_root.is_file():
            if self._matches(local_root.name):
                yield self._make_item(str(local_root), local_root)
            return

        iterator = local_root.rglob("*") if self.recursive else local_root.glob("*")
        for path in iterator:
            if not path.is_file():
                continue
            if not self.follow_symlinks and path.is_symlink():
                continue
            if self._matches(path.name):
                yield self._make_item(str(path), path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _matches(self, name: str) -> bool:
        if not any(fnmatch(name, p) for p in self.include):
            return False
        return not any(fnmatch(name, p) for p in self.exclude)

    @staticmethod
    def _make_item(uri: str, path: Path | None = None) -> SourceItem:
        size = path.stat().st_size if path else 0
        return SourceItem(
            uri=uri,
            suggested_doc_id=os.path.basename(uri),
            metadata={"size_bytes": size, "ext": os.path.splitext(uri)[1].lstrip(".")},
        )

    def _discover_fsspec(self, source: str) -> Iterable[SourceItem]:
        try:
            import fsspec
        except ImportError as e:  # pragma: no cover -- only triggers on cloud URIs
            raise ImportError(
                "Ingesting from a non-local URI requires fsspec. Install with: pip install fsspec"
            ) from e

        fs, root = fsspec.core.url_to_fs(source)
        for path in fs.find(root):
            name = os.path.basename(path)
            if self._matches(name):
                # fsspec strips the scheme; re-attach it for downstream parsers.
                scheme = source.split("://", 1)[0]
                yield SourceItem(
                    uri=f"{scheme}://{path}",
                    suggested_doc_id=name,
                    metadata={"ext": os.path.splitext(name)[1].lstrip(".")},
                )
