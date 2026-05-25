# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Sink registry: short-name lookup + dotted-path import for YAML configs."""

from __future__ import annotations

import importlib
from typing import Any

from lake4rag.sinks.base import BaseSink

_REGISTRY: dict[str, type[BaseSink]] = {}


def register_sink(name: str):
    """Decorator: register a sink class under ``name``."""

    def _wrap(cls: type[BaseSink]) -> type[BaseSink]:
        if not issubclass(cls, BaseSink):
            raise TypeError(f"{cls!r} is not a BaseSink subclass")
        _REGISTRY[name] = cls
        return cls

    return _wrap


def get_sink(name: str, **kwargs: Any) -> BaseSink:
    """Resolve ``name`` to a sink instance.

    ``name`` is either a short alias (``"inmemory"``, ``"pgvector"``,
    ``"mongodb"``, ``"qdrant"``, ``"milvus"``, ``"pinecone"``) or a
    dotted Python path to a custom :class:`BaseSink` subclass.
    """
    if name in _REGISTRY:
        return _REGISTRY[name](**kwargs)

    if "." in name:
        mod, _, attr = name.rpartition(".")
        cls = getattr(importlib.import_module(mod), attr)
        return cls(**kwargs)

    raise KeyError(
        f"Unknown sink {name!r}. Known short aliases: "
        f"{sorted(_REGISTRY)}; or pass a dotted path to a BaseSink subclass."
    )


__all__ = ["get_sink", "register_sink"]
