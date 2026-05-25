# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Chunker registry: short-name lookup + dotted-path import for YAML configs."""

from __future__ import annotations

import importlib
from typing import Any

from lake4rag.chunkers.base import BaseChunker

_REGISTRY: dict[str, type[BaseChunker]] = {}


def register_chunker(name: str):
    """Decorator: register a chunker class under ``name``."""

    def _wrap(cls: type[BaseChunker]) -> type[BaseChunker]:
        if not issubclass(cls, BaseChunker):
            raise TypeError(f"{cls!r} is not a BaseChunker subclass")
        _REGISTRY[name] = cls
        return cls

    return _wrap


def get_chunker(name: str, **kwargs: Any) -> BaseChunker:
    """Resolve ``name`` to a chunker instance.

    ``name`` is either a short alias (``"recursive"``, ``"token"``,
    ``"sentence"``, ``"fixed"``, ``"markdown_header"``) or a dotted
    Python path to a custom :class:`BaseChunker` subclass.
    """
    if name in _REGISTRY:
        return _REGISTRY[name](**kwargs)

    if "." in name:
        mod, _, attr = name.rpartition(".")
        cls = getattr(importlib.import_module(mod), attr)
        return cls(**kwargs)

    raise KeyError(
        f"Unknown chunker {name!r}. Known short aliases: "
        f"{sorted(_REGISTRY)}; or pass a dotted path to a BaseChunker subclass."
    )


__all__ = ["get_chunker", "register_chunker"]
