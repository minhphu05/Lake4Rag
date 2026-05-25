# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Deterministic mock / stub embedder for tests, demos, and CI.

Same input always yields the same vector, so we can write fast,
offline, repeatable tests for the whole pipeline without burning real
API credits.

DO NOT use this in production -- it has no semantic meaning whatsoever.
"""

from __future__ import annotations

import hashlib
import struct

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder


@register_embedder("mock")
@register_embedder("hash")
class MockEmbedder(BaseEmbedder):
    """Map a string to a fixed-dim float vector deterministically.

    Args:
        dim: Output dimensionality (4 .. 4096).
        model: Logical model name to record in Gold.
        batch_size: Texts per ``embed_batch`` call.
    """

    name = "mock"
    PRICE_PER_1M_TOKENS_USD = 0.0

    def __init__(
        self,
        *,
        dim: int = 64,
        model: str = "mock-embedder-v1",
        batch_size: int = 256,
    ) -> None:
        super().__init__()
        if dim < 4 or dim > 4096:
            raise ValueError("dim must be between 4 and 4096")
        self.dim = dim
        self.model = model
        self.batch_size = batch_size
        self.max_retries = 1  # no point retrying a pure function

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self._record_cost(tokens=sum(len((t or "").split()) for t in texts))
        return [self._hash_to_vec(t or "") for t in texts]

    # ------------------------------------------------------------------
    def _hash_to_vec(self, text: str) -> list[float]:
        needed = self.dim * 4
        material = b""
        counter = 0
        while len(material) < needed:
            h = hashlib.sha256(f"{counter}|{text}".encode()).digest()
            material += h
            counter += 1
        floats = []
        for i in range(self.dim):
            chunk = material[i * 4 : i * 4 + 4]
            (value,) = struct.unpack("<I", chunk)
            floats.append(value / 2147483648.0 - 1.0)
        norm = sum(f * f for f in floats) ** 0.5 or 1.0
        return [f / norm for f in floats]


# Back-compat alias for callers that imported the old name.
HashEmbedder = MockEmbedder

__all__ = ["HashEmbedder", "MockEmbedder"]
