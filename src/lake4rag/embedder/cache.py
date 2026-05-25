# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Cache wrapper for any :class:`BaseEmbedder`.

Inspired by LangChain's ``CacheBackedEmbeddings`` but built to fit
Lake4Rag's stack:

* **Two-tier cache**: in-memory dict (fast) backed by a JSONL file
  on disk (resilient across restarts).
* **Cache key** = ``sha256(model + text)`` so swapping models
  invalidates everything correctly.
* **Wraps any** ``BaseEmbedder`` -- the underlying embedder is
  instantiated once and the cache transparently serves repeats.
* **Honest stats**: ``cache.hits`` / ``cache.misses`` so users can
  see exactly how much they're saving.

Note: this is **complementary to** Lake4Rag's existing Gold-table
content-hash dedup (which already prevents re-embedding *chunks*
that haven't changed). The cache is for **ad-hoc queries** -- e.g.
when the same query string is embedded a thousand times by a chatbot.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.cost import CostTracker
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CacheStats:
    """Hit / miss counters for an :class:`EmbeddingCache`."""

    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class EmbeddingCache(BaseEmbedder):
    """Drop-in cache wrapper around any :class:`BaseEmbedder`.

    Args:
        underlying: The real embedder to call on cache misses.
        cache_path: Optional file path for JSONL persistent cache. If
            ``None`` the cache is RAM-only.
        max_in_memory: Soft cap for the in-memory dict; oldest entries
            are evicted (FIFO) above this.
        flush_every: Persist to disk after this many new misses (0 =
            persist on every miss; -1 = never auto-persist, only on
            ``flush()`` / ``close()``).

    Example::

        from lake4rag.embedder import VoyageEmbedder, EmbeddingCache
        cached = EmbeddingCache(
            VoyageEmbedder(model="voyage-2"),
            cache_path="./.embed_cache.jsonl",
        )
        pipeline.with_embedder(cached)

        # Later:
        print(cached.cache_stats)        # CacheStats(hits=...,misses=...)
    """

    name = "cache"

    def __init__(
        self,
        underlying: BaseEmbedder,
        *,
        cache_path: str | Path | None = None,
        max_in_memory: int = 100_000,
        flush_every: int = 100,
    ) -> None:
        super().__init__()
        if not isinstance(underlying, BaseEmbedder):
            raise TypeError(f"underlying must be a BaseEmbedder, got {type(underlying).__name__}")
        self._under = underlying
        self.model = underlying.model or underlying.name
        self.dim = underlying.dim
        self.batch_size = underlying.batch_size
        self.max_retries = underlying.max_retries
        # Cost tracking forwarded from underlying (it does the real spend).
        self.cost: CostTracker = underlying.cost

        self.cache_path: Path | None = Path(cache_path) if cache_path else None
        self.max_in_memory = max_in_memory
        self.flush_every = flush_every
        self._cache: dict[str, list[float]] = {}
        self._dirty = 0
        self.cache_stats = CacheStats()

        if self.cache_path is not None:
            self._load_from_disk()

    # ------------------------------------------------------------------
    # BaseEmbedder API
    # ------------------------------------------------------------------
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # 1. Look up existing entries.
        keys = [self._key(t) for t in texts]
        results: list[list[float] | None] = []
        misses_idx: list[int] = []
        misses_text: list[str] = []
        for i, k in enumerate(keys):
            cached = self._cache.get(k)
            if cached is not None:
                results.append(cached)
                self.cache_stats.hits += 1
            else:
                results.append(None)
                misses_idx.append(i)
                misses_text.append(texts[i])

        # 2. Run the underlying embedder on the misses.
        if misses_text:
            self.cache_stats.misses += len(misses_text)
            new_vectors = self._under.embed_batch(misses_text)
            if len(new_vectors) != len(misses_text):
                raise RuntimeError(
                    f"Underlying embedder {self._under.name!r} returned "
                    f"{len(new_vectors)} vectors for {len(misses_text)} inputs."
                )
            for i, vec in zip(misses_idx, new_vectors, strict=True):
                key = keys[i]
                self._cache[key] = vec
                results[i] = vec
                self._dirty += 1
                if self.flush_every >= 0 and self._dirty >= self.flush_every and self.cache_path:
                    self.flush()
            # Pick up dim if underlying just learned it.
            if not self.dim and self._under.dim:
                self.dim = self._under.dim
            self._evict_if_oversized()

        return [r for r in results if r is not None]

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        # Reuse the sync logic for hits; only the misses go async.
        keys = [self._key(t) for t in texts]
        results: list[list[float] | None] = []
        misses_idx: list[int] = []
        misses_text: list[str] = []
        for i, k in enumerate(keys):
            cached = self._cache.get(k)
            if cached is not None:
                results.append(cached)
                self.cache_stats.hits += 1
            else:
                results.append(None)
                misses_idx.append(i)
                misses_text.append(texts[i])

        if misses_text:
            self.cache_stats.misses += len(misses_text)
            new_vectors = await self._under.embed_batch_async(misses_text)
            for i, vec in zip(misses_idx, new_vectors, strict=True):
                self._cache[keys[i]] = vec
                results[i] = vec
                self._dirty += 1
            self._evict_if_oversized()

        return [r for r in results if r is not None]

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------
    def flush(self) -> None:
        """Append any pending entries to the on-disk cache file."""
        if self.cache_path is None or self._dirty == 0:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Write the FULL cache (atomic-ish). Append-only would let the
            # file grow unbounded; for a typical query cache the dict is
            # small and a full rewrite is cheaper than a compaction loop.
            with self.cache_path.open("w", encoding="utf-8") as fh:
                for key, vec in self._cache.items():
                    fh.write(json.dumps({"k": key, "v": vec}) + "\n")
            self._dirty = 0
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("EmbeddingCache flush failed: %r", e)

    def clear(self) -> None:
        """Empty the in-memory cache (and the disk file if persistent)."""
        self._cache.clear()
        self.cache_stats = CacheStats()
        if self.cache_path is not None:
            with contextlib.suppress(FileNotFoundError):
                self.cache_path.unlink()

    def __len__(self) -> int:
        return len(self._cache)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _key(self, text: str) -> str:
        h = hashlib.sha256()
        h.update((self.model or "unknown").encode("utf-8"))
        h.update(b"::")
        h.update(text.encode("utf-8"))
        return h.hexdigest()

    def _evict_if_oversized(self) -> None:
        if self.max_in_memory <= 0:
            return
        excess = len(self._cache) - self.max_in_memory
        if excess <= 0:
            return
        # FIFO eviction (Python 3.7+ dict preserves insertion order).
        for k in list(self._cache.keys())[:excess]:
            self._cache.pop(k, None)

    def _load_from_disk(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            with self.cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and "k" in obj and "v" in obj:
                            self._cache[obj["k"]] = obj["v"]
                    except json.JSONDecodeError:
                        continue
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("EmbeddingCache load failed: %r", e)


__all__ = ["CacheStats", "EmbeddingCache"]
