# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""OpenAI embedder."""

from __future__ import annotations

import os

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder

_OPENAI_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

_OPENAI_PRICE_PER_1M: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


@register_embedder("openai")
class OpenAIEmbedder(BaseEmbedder):
    """Embed text via the OpenAI Embeddings API."""

    name = "openai"

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 128,
        max_retries: int = 5,
        dim: int | None = None,
    ) -> None:
        super().__init__()

        try:
            import openai
        except ImportError as e:
            raise ImportError(
                "OpenAIEmbedder requires the 'openai' extra. "
                "Install with: pip install 'lake4rag[openai]'"
            ) from e

        import openai

        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.dim = dim or _OPENAI_DIMS.get(model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _OPENAI_PRICE_PER_1M.get(model, 0.0)
        self._truncate_dim = dim if dim and model.startswith("text-embedding-3") else None

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not provided. Pass `api_key=` or set $OPENAI_API_KEY.")

        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, object] = {"model": self.model, "input": texts}
        if self._truncate_dim is not None:
            kwargs["dimensions"] = self._truncate_dim
        resp = self._client.embeddings.create(**kwargs)  # type: ignore[arg-type]
        embeddings = [d.embedding for d in resp.data]
        if self.dim == 0 and embeddings:
            self.dim = len(embeddings[0])
        if resp.usage and resp.usage.total_tokens:
            self._record_cost(tokens=int(resp.usage.total_tokens))
        return embeddings

    @property
    def RETRYABLE_EXCEPTIONS(self) -> tuple[type[BaseException], ...]:  # type: ignore[override]
        try:
            from openai import APIConnectionError, APITimeoutError, RateLimitError

            return (
                RateLimitError,
                APIConnectionError,
                APITimeoutError,
                TimeoutError,
                ConnectionError,
            )
        except Exception:  # pragma: no cover -- best effort
            return (TimeoutError, ConnectionError)


__all__ = ["OpenAIEmbedder"]
