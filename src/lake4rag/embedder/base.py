# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract embedder.

The base class handles the boring-but-critical parts:

* Splitting a long list of texts into provider-friendly batches.
* Exponential-backoff retries on transient failures (via ``tenacity``).
* Producing a Polars DataFrame conforming to :data:`GOLD_SCHEMA` with
  the canonical ``vector`` column.
* Cost tracking via :class:`lake4rag.embedder.cost.CostTracker`.

Concrete subclasses only implement :meth:`embed_batch` (sync) and
optionally :meth:`embed_batch_async` (defaults to running the sync
path in a thread). The framework prefers async-first whenever the
underlying SDK supports it.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import ClassVar

import polars as pl
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from lake4rag.embedder.cost import CostTracker
from lake4rag.utils.logging import get_logger
from lake4rag.utils.schemas import GOLD_SCHEMA, validate_schema

logger = get_logger(__name__)


class BaseEmbedder(ABC):
    """Embed Silver chunks into Gold rows.

    Subclasses MUST implement:

    * :meth:`embed_batch` -- synchronous batch call.
    * The :attr:`name`, :attr:`model`, and :attr:`dim` attributes
      (or override the equivalent properties).

    Subclasses MAY override:

    * :meth:`embed_batch_async` -- defaults to ``asyncio.to_thread``
      around the sync call. Backends with a native async SDK should
      override.
    * :attr:`RETRYABLE_EXCEPTIONS` -- tuple of provider-specific
      transient exceptions.
    * :attr:`PRICE_PER_1M_TOKENS_USD` -- cost tracking integration.
    """

    name: str = "base"
    model: str = ""
    dim: int = 0
    batch_size: int = 64
    max_retries: int = 5
    backoff_initial: float = 1.0
    backoff_max: float = 30.0

    OUTPUT_SCHEMA: ClassVar[dict[str, pl.DataType]] = GOLD_SCHEMA

    PRICE_PER_1M_TOKENS_USD: ClassVar[float] = 0.0
    RETRYABLE_EXCEPTIONS: ClassVar[tuple[type[BaseException], ...]] = (
        TimeoutError,
        ConnectionError,
    )

    def __init__(self) -> None:
        self.cost = CostTracker()

    # ------------------------------------------------------------------
    # Public sync API
    # ------------------------------------------------------------------
    def embed(self, silver_df: pl.DataFrame) -> pl.DataFrame:
        """Embed every Silver row and return a Gold DataFrame.

        Sync-friendly entry point. Subclasses do not override this --
        they implement :meth:`embed_batch` instead.
        """
        if silver_df.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        texts = silver_df["text"].to_list()
        all_vectors = self._embed_texts_sync(texts)
        return self._build_gold(silver_df, all_vectors)

    async def embed_async(self, silver_df: pl.DataFrame) -> pl.DataFrame:
        """Async version of :meth:`embed`."""
        if silver_df.is_empty():
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        texts = silver_df["text"].to_list()
        all_vectors = await self._embed_texts_async(texts)
        return self._build_gold(silver_df, all_vectors)

    def embed_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "text",
        out_col: str = "vector",
    ) -> pl.DataFrame:
        """Embed an arbitrary DataFrame's text column.

        Adds a single ``out_col`` (``List(Float32)``). Useful when
        chaining outside the standard Silver→Gold flow (e.g. embedding
        ad-hoc query strings).
        """
        if text_col not in df.columns:
            raise ValueError(f"Column {text_col!r} not in DataFrame: {df.columns}")
        texts = df[text_col].to_list()
        vectors = self._embed_texts_sync(texts)
        return df.with_columns(pl.Series(out_col, vectors, dtype=pl.List(pl.Float32)))

    async def embed_dataframe_async(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "text",
        out_col: str = "vector",
    ) -> pl.DataFrame:
        """Async version of :meth:`embed_dataframe`."""
        if text_col not in df.columns:
            raise ValueError(f"Column {text_col!r} not in DataFrame: {df.columns}")
        texts = df[text_col].to_list()
        vectors = await self._embed_texts_async(texts)
        return df.with_columns(pl.Series(out_col, vectors, dtype=pl.List(pl.Float32)))

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------
    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Call the underlying provider on one batch.

        MUST raise on transient failures; the base class will retry
        according to :attr:`RETRYABLE_EXCEPTIONS`. Permanent failures
        (auth, etc.) should NOT be wrapped -- let them propagate.
        """

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        """Async batch call. Default offloads to a worker thread.

        Backends with a native async SDK should override this for real
        concurrency. The default keeps the framework usable from
        ``asyncio`` code without forcing every backend to do double
        work.
        """
        return await asyncio.to_thread(self.embed_batch, texts)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _embed_texts_sync(self, texts: list[str]) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        for batch in self._batched(texts):
            vectors = self._embed_with_retry(batch)
            all_vectors.extend(vectors)
        if len(all_vectors) != len(texts):
            raise RuntimeError(
                f"Embedder {self.name!r} returned {len(all_vectors)} vectors "
                f"for {len(texts)} inputs."
            )
        return all_vectors

    async def _embed_texts_async(self, texts: list[str]) -> list[list[float]]:
        batches = list(self._batched(texts))

        async def _one(idx: int, batch: list[str]) -> tuple[int, list[list[float]]]:
            vectors = await self._embed_batch_async_with_retry(batch)
            return idx, vectors

        results = await asyncio.gather(*(_one(i, b) for i, b in enumerate(batches)))
        ordered = sorted(results, key=lambda x: x[0])
        all_vectors: list[list[float]] = []
        for _, v in ordered:
            all_vectors.extend(v)
        if len(all_vectors) != len(texts):
            raise RuntimeError(
                f"Embedder {self.name!r} returned {len(all_vectors)} vectors "
                f"for {len(texts)} inputs."
            )
        return all_vectors

    def _build_gold(self, silver_df: pl.DataFrame, vectors: list[list[float]]) -> pl.DataFrame:
        gold = silver_df.select(["chunk_id", "doc_id", "text", "content_hash"]).with_columns(
            [
                pl.Series("vector", vectors, dtype=pl.List(pl.Float32)),
                pl.lit(int(self.dim or (len(vectors[0]) if vectors else 0)), dtype=pl.UInt32).alias(
                    "vector_dim"
                ),
                pl.lit(self.model or self.name).alias("model"),
                pl.lit(datetime.now(tz=timezone.utc)).alias("embedded_at"),
                pl.lit("{}").alias("metadata"),
            ]
        )
        validate_schema(gold, self.OUTPUT_SCHEMA, where=f"embedder:{self.name}")
        return gold.select(list(self.OUTPUT_SCHEMA.keys()))

    def _batched(self, texts: list[str]):
        size = max(1, self.batch_size)
        for i in range(0, len(texts), size):
            yield texts[i : i + size]

    def _embed_with_retry(self, batch: list[str]) -> list[list[float]]:
        from lake4rag.embedder.retry import make_retry_controller

        controller = make_retry_controller(
            max_attempts=max(1, self.max_retries),
            initial_wait=self.backoff_initial,
            max_wait=self.backoff_max,
            retry_on=tuple(self.RETRYABLE_EXCEPTIONS),
        )
        for attempt in controller:
            with attempt:
                return self.embed_batch(batch)
        return []  # unreachable

    async def _embed_batch_async_with_retry(self, batch: list[str]) -> list[list[float]]:
        controller = AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(max(1, self.max_retries)),
            wait=wait_exponential_jitter(initial=self.backoff_initial, max=self.backoff_max),
            retry=retry_if_exception_type(tuple(self.RETRYABLE_EXCEPTIONS)),
        )
        async for attempt in controller:
            with attempt:
                return await self.embed_batch_async(batch)
        return []  # unreachable

    # ------------------------------------------------------------------
    # Cost tracking sugar
    # ------------------------------------------------------------------
    def _record_cost(self, *, tokens: int) -> None:
        if self.PRICE_PER_1M_TOKENS_USD <= 0:
            return
        self.cost.record(
            model=self.model or self.name,
            tokens=tokens,
            price_per_1m_tokens_usd=self.PRICE_PER_1M_TOKENS_USD,
        )


__all__ = ["BaseEmbedder", "CostTracker"]
