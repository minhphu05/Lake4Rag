# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Voyage AI embedder (https://docs.voyageai.com/)."""

from __future__ import annotations

import os

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder

# Default output dimensions for the most popular Voyage models.
_VOYAGE_DIMS: dict[str, int] = {
    "voyage-2": 1024,
    "voyage-large-2": 1536,
    "voyage-code-2": 1536,
    "voyage-3": 1024,
    "voyage-3-large": 2048,
    "voyage-3-lite": 512,
    "voyage-4": 1024,
    "voyage-4-large": 2048,
    "voyage-4-lite": 512,
}

# Provider-published USD per 1M input tokens (subject to change; passed to CostTracker).
_VOYAGE_PRICE_PER_1M: dict[str, float] = {
    "voyage-2": 0.10,
    "voyage-large-2": 0.18,
    "voyage-code-2": 0.18,
    "voyage-3": 0.06,
    "voyage-3-large": 0.18,
    "voyage-3-lite": 0.02,
    "voyage-4": 0.06,
    "voyage-4-large": 0.12,
    "voyage-4-lite": 0.02,
}


@register_embedder("voyage")
class VoyageEmbedder(BaseEmbedder):
    """Embed text via the Voyage AI API."""

    name = "voyage"

    def __init__(
        self,
        *,
        model: str = "voyage-2",
        api_key: str | None = None,
        batch_size: int = 128,
        max_retries: int = 5,
        input_type: str = "document",
        dim: int | None = None,
    ) -> None:
        super().__init__()

        try:
            import voyageai
        except ImportError as e:
            raise ImportError(
                "VoyageEmbedder requires the 'voyage' extra. "
                "Install with: pip install 'lake4rag[voyage]'"
            ) from e

        import voyageai

        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.input_type = input_type
        self.dim = dim or _VOYAGE_DIMS.get(model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _VOYAGE_PRICE_PER_1M.get(model, 0.0)

        api_key = api_key or os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError("Voyage API key not provided. Pass `api_key=` or set $VOYAGE_API_KEY.")

        self._client = voyageai.Client(api_key=api_key)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        result = self._client.embed(
            texts=texts,
            model=self.model,
            input_type=self.input_type,
        )
        embeddings = result.embeddings  # type: ignore[attr-defined]
        if self.dim == 0 and embeddings:
            self.dim = len(embeddings[0])

        # Voyage returns total_tokens on the response object.
        tokens = int(getattr(result, "total_tokens", 0) or 0)
        if tokens:
            self._record_cost(tokens=tokens)
        return embeddings

    @property
    def RETRYABLE_EXCEPTIONS(self) -> tuple[type[BaseException], ...]:  # type: ignore[override]
        try:
            from voyageai.error import (
                APIConnectionError,
                RateLimitError,
                ServiceUnavailableError,
            )

            return (
                RateLimitError,
                APIConnectionError,
                ServiceUnavailableError,
                TimeoutError,
                ConnectionError,
            )
        except Exception:  # pragma: no cover -- best effort
            return (TimeoutError, ConnectionError)


__all__ = ["VoyageEmbedder"]
