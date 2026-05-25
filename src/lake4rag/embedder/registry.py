# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Embedder registry: short-name lookup + dotted-path import for YAML configs."""

from __future__ import annotations

import importlib
from typing import Any

from lake4rag.embedder.base import BaseEmbedder

_REGISTRY: dict[str, type[BaseEmbedder]] = {}


def register_embedder(name: str):
    """Decorator: register an embedder class under ``name``."""

    def _wrap(cls: type[BaseEmbedder]) -> type[BaseEmbedder]:
        if not issubclass(cls, BaseEmbedder):
            raise TypeError(f"{cls!r} is not a BaseEmbedder subclass")
        _REGISTRY[name] = cls
        return cls

    return _wrap


def get_embedder(name: str, **kwargs: Any) -> BaseEmbedder:
    """Resolve ``name`` to an embedder instance.

    ``name`` is either a short alias (``"mock"``, ``"voyage"``,
    ``"openai"``, ``"local"``) or a dotted Python path to a custom
    :class:`BaseEmbedder` subclass.
    """
    if name in _REGISTRY:
        return _REGISTRY[name](**kwargs)

    if "." in name:
        mod, _, attr = name.rpartition(".")
        cls = getattr(importlib.import_module(mod), attr)
        return cls(**kwargs)

    raise KeyError(
        f"Unknown embedder {name!r}. Known short aliases: "
        f"{sorted(_REGISTRY)}; or pass a dotted path to a BaseEmbedder subclass."
    )


__all__ = ["get_embedder", "register_embedder"]
