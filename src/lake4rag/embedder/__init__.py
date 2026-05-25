# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Embedders: batched, retried, rate-limit-aware embedding calls.

Built-in embedders (sync + async):

* :class:`MockEmbedder`                   -- deterministic test stub.
* :class:`VoyageEmbedder`                 -- Voyage AI hosted API.
* :class:`OpenAIEmbedder`                 -- OpenAI hosted API.
* :class:`LocalSentenceTransformersEmbedder` -- local Hugging Face models.

Cross-cutting helpers:

* :class:`CostTracker`        -- per-embedder token / dollar accounting.
* :func:`pack_batches`        -- token-budget aware bin-packer.
* :func:`make_retry_controller` / :func:`make_async_retry_controller`
  -- shared exponential-backoff policy via ``tenacity``.
* :func:`get_embedder` / :func:`register_embedder` -- registry / factory.
"""

from __future__ import annotations

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.batching import pack_batches, whitespace_token_count
from lake4rag.embedder.cache import CacheStats, EmbeddingCache
from lake4rag.embedder.cost import CostTracker
from lake4rag.embedder.mock import HashEmbedder, MockEmbedder
from lake4rag.embedder.registry import get_embedder, register_embedder
from lake4rag.embedder.retry import (
    call_with_retry,
    make_async_retry_controller,
    make_retry_controller,
)

__all__ = [
    "BaseEmbedder",
    "CacheStats",
    "CostTracker",
    "EmbeddingCache",
    "HashEmbedder",
    "MockEmbedder",
    "call_with_retry",
    "get_embedder",
    "make_async_retry_controller",
    "make_retry_controller",
    "pack_batches",
    "register_embedder",
    "whitespace_token_count",
]


def __getattr__(name: str):  # PEP 562: lazy load optional embedders
    if name == "VoyageEmbedder":
        from lake4rag.embedder.voyage import VoyageEmbedder

        return VoyageEmbedder
    if name == "OpenAIEmbedder":
        from lake4rag.embedder.openai import OpenAIEmbedder

        return OpenAIEmbedder
    if name == "LocalSentenceTransformersEmbedder":
        from lake4rag.embedder.local import LocalSentenceTransformersEmbedder

        return LocalSentenceTransformersEmbedder
    raise AttributeError(f"module 'lake4rag.embedder' has no attribute {name!r}")
