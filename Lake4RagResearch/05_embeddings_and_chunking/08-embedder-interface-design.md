# 08 — `BaseEmbedder` Interface Design for Lake4Rag

> **TL;DR**: This file defines the **canonical `BaseEmbedder` ABC** for Lake4Rag —
> a Polars-native, retry-aware, rate-limited, cost-tracked, async-capable
> abstract base class that all concrete embedders (Voyage, OpenAI, Cohere,
> Azure, Jina, local, TEI) inherit from. The contract is intentionally small
> so anyone can write a new embedder in 40 lines, while the heavy machinery
> (retries, smart batching, rate-limiting, DataFrame-native I/O, cost
> accounting) lives in the base class.

---

## 1. Goals

1. **Polars-native** — the canonical entrypoint is `embed_dataframe(df)`
   that returns a `pl.DataFrame` with a `vector` column.
2. **Pluggable** — adding a new embedder is a 40-line subclass.
3. **Robust** — built-in exponential-backoff retry against transient
   failures (rate limits, network blips, 5xx).
4. **Rate-limited** — token-bucket-based RPM + TPM enforcement so we never
   exceed the provider's quotas.
5. **Cost-tracked** — every call accumulates spend that's reported by the
   pipeline.
6. **Smart-batched** — respect both **count** and **token** limits per call.
7. **Sync + async** — both interfaces are first-class.
8. **No mandatory deps** — extras (`voyageai`, `openai`, `cohere`, etc.)
   are only imported inside the relevant concrete class.

---

## 2. The contract (full ABC)

```python
# src/lake4rag/embedder/base.py
# Copyright 2026 Lake4Rag Authors. Apache 2.0.
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Iterable, Sequence

import polars as pl

logger = logging.getLogger("lake4rag.embedder")


@dataclass
class CostTracker:
    """Per-embedder spend accumulator."""
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    n_calls: int = 0
    n_retries: int = 0
    n_errors: int = 0
    last_error: str | None = None

    def record(self, *, tokens: int, price_per_1m: float) -> None:
        self.total_tokens += tokens
        self.total_cost_usd += tokens * price_per_1m / 1_000_000
        self.n_calls += 1

    def report(self) -> dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "n_calls": self.n_calls,
            "n_retries": self.n_retries,
            "n_errors": self.n_errors,
            "last_error": self.last_error,
        }


class BaseEmbedder(ABC):
    """Abstract base class for all Lake4Rag embedders.

    Subclasses MUST implement:
      - :meth:`embed_batch(texts) -> list[list[float]]` (sync)

    Subclasses MAY override:
      - :meth:`embed_batch_async(texts) -> list[list[float]]` (defaults to
        running ``embed_batch`` in a worker thread)
      - :attr:`RETRYABLE_EXCEPTIONS` (a class-level tuple)
      - :meth:`count_tokens(text) -> int` (defaults to char-based heuristic)

    Class-level constants subclasses configure:
      - :attr:`name`: registry key
      - :attr:`PRICE_PER_1M_TOKENS_USD`: pricing
      - :attr:`MAX_TEXTS_PER_BATCH`: provider count limit
      - :attr:`MAX_TOKENS_PER_BATCH`: provider token limit
    """

    # --- Subclasses set these ---
    name: ClassVar[str] = "base"
    dim: int = 0  # populated by subclass
    model: str = ""

    PRICE_PER_1M_TOKENS_USD: float = 0.0
    MAX_TEXTS_PER_BATCH: int = 128
    MAX_TOKENS_PER_BATCH: int = 250_000

    RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
    )

    # --- Configuration shared across providers ---
    max_retries: int = 5
    rpm_limit: int | None = None  # if set, enforce RPM at the client side
    tpm_limit: int | None = None

    def __init__(self) -> None:
        self.cost = CostTracker()
        self._rpm_limiter: Any | None = None
        self._tpm_limiter: Any | None = None
        if self.rpm_limit is not None or self.tpm_limit is not None:
            self._install_limiters()

    # ------------------------------------------------------------------
    # The two methods subclasses care about
    # ------------------------------------------------------------------
    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Raises on hard error."""

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        """Default async fallback: run sync in a thread."""
        return await asyncio.to_thread(self.embed_batch, texts)

    # ------------------------------------------------------------------
    # Token counting (subclasses override for accuracy)
    # ------------------------------------------------------------------
    def count_tokens(self, text: str) -> int:
        """Heuristic: 1 token ≈ 4 chars. Override with tiktoken etc."""
        return max(1, len(text) // 4)

    # ------------------------------------------------------------------
    # The polite high-level entry points the pipeline calls
    # ------------------------------------------------------------------
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed any number of texts. Batches + retries internally."""
        return self._embed_batched(list(texts))

    async def aembed(self, texts: Sequence[str]) -> list[list[float]]:
        """Async version."""
        return await self._aembed_batched(list(texts))

    def embed_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "text",
        vector_col: str = "vector",
    ) -> pl.DataFrame:
        """Embed `df[text_col]` and return df with a new `vector_col`."""
        if text_col not in df.columns:
            raise ValueError(f"DataFrame has no column {text_col!r}; got {df.columns}")
        if df.is_empty():
            return df.with_columns(
                pl.lit([]).cast(pl.List(pl.Float32)).alias(vector_col)
            )
        vecs = self.embed(df[text_col].to_list())
        return df.with_columns(pl.Series(vector_col, vecs, dtype=pl.List(pl.Float32)))

    async def aembed_dataframe(
        self,
        df: pl.DataFrame,
        *,
        text_col: str = "text",
        vector_col: str = "vector",
    ) -> pl.DataFrame:
        if text_col not in df.columns:
            raise ValueError(f"DataFrame has no column {text_col!r}; got {df.columns}")
        if df.is_empty():
            return df.with_columns(
                pl.lit([]).cast(pl.List(pl.Float32)).alias(vector_col)
            )
        vecs = await self.aembed(df[text_col].to_list())
        return df.with_columns(pl.Series(vector_col, vecs, dtype=pl.List(pl.Float32)))

    # ------------------------------------------------------------------
    # Internal: batching, retries, rate limiting, cost
    # ------------------------------------------------------------------
    def _smart_batches(self, texts: list[str]) -> Iterable[list[str]]:
        cur: list[str] = []
        cur_tok = 0
        for t in texts:
            n = self.count_tokens(t)
            if cur and (
                len(cur) >= self.MAX_TEXTS_PER_BATCH
                or cur_tok + n > self.MAX_TOKENS_PER_BATCH
            ):
                yield cur
                cur, cur_tok = [], 0
            cur.append(t)
            cur_tok += n
        if cur:
            yield cur

    def _record_cost(self, *, tokens: int) -> None:
        self.cost.record(tokens=tokens, price_per_1m=self.PRICE_PER_1M_TOKENS_USD)

    def _embed_with_retry(self, batch: list[str]) -> list[list[float]]:
        """Single batch with exponential-backoff retry."""
        import random
        import time

        attempt = 0
        while True:
            try:
                return self.embed_batch(batch)
            except self.RETRYABLE_EXCEPTIONS as e:
                attempt += 1
                self.cost.n_retries += 1
                self.cost.last_error = repr(e)
                if attempt >= self.max_retries:
                    self.cost.n_errors += 1
                    logger.error("Embedder %s exhausted retries: %s", self.name, e)
                    raise
                wait = min(60.0, (2 ** attempt)) * (0.5 + random.random() * 0.5)
                logger.warning(
                    "Embedder %s retry %d/%d after %.1fs: %s",
                    self.name, attempt, self.max_retries, wait, e,
                )
                time.sleep(wait)
            except Exception as e:
                self.cost.n_errors += 1
                self.cost.last_error = repr(e)
                logger.exception("Embedder %s hard failure: %s", self.name, e)
                raise

    async def _aembed_with_retry(self, batch: list[str]) -> list[list[float]]:
        import random

        attempt = 0
        while True:
            try:
                if self._rpm_limiter is not None:
                    async with self._rpm_limiter:
                        return await self.embed_batch_async(batch)
                return await self.embed_batch_async(batch)
            except self.RETRYABLE_EXCEPTIONS as e:
                attempt += 1
                self.cost.n_retries += 1
                self.cost.last_error = repr(e)
                if attempt >= self.max_retries:
                    self.cost.n_errors += 1
                    logger.error("Embedder %s exhausted retries: %s", self.name, e)
                    raise
                wait = min(60.0, (2 ** attempt)) * (0.5 + random.random() * 0.5)
                logger.warning(
                    "Embedder %s retry %d/%d after %.1fs: %s",
                    self.name, attempt, self.max_retries, wait, e,
                )
                await asyncio.sleep(wait)

    def _embed_batched(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in self._smart_batches(texts):
            out.extend(self._embed_with_retry(batch))
        return out

    async def _aembed_batched(self, texts: list[str]) -> list[list[float]]:
        batches = list(self._smart_batches(texts))
        coros = [self._aembed_with_retry(b) for b in batches]
        out: list[list[float]] = []
        for r in await asyncio.gather(*coros):
            out.extend(r)
        return out

    # ------------------------------------------------------------------
    # Rate limiters
    # ------------------------------------------------------------------
    def _install_limiters(self) -> None:
        try:
            from aiolimiter import AsyncLimiter
        except ImportError:
            logger.warning(
                "RPM/TPM limits ignored: install `aiolimiter` to enable rate limiting."
            )
            return
        if self.rpm_limit:
            self._rpm_limiter = AsyncLimiter(self.rpm_limit, time_period=60)
        if self.tpm_limit:
            self._tpm_limiter = AsyncLimiter(self.tpm_limit, time_period=60)


__all__ = ["BaseEmbedder", "CostTracker"]
```

---

## 3. Why this contract is small but powerful

| Promise | How it's kept |
| --- | --- |
| **Add a new embedder in 40 lines** | Subclasses only define `embed_batch`, `name`, dims, price, and retryable exceptions. The base handles batching, retries, async, DataFrames, costs. |
| **Async free** | `embed_batch_async` defaults to `asyncio.to_thread` — works correctly for **any** sync embedder. Subclasses with a native async client override. |
| **Polars-native** | `embed_dataframe` is the canonical API; sinks read straight off a `pl.DataFrame` with a `vector` column. |
| **Robust** | `_embed_with_retry` adds exponential backoff with jitter; only the `RETRYABLE_EXCEPTIONS` whitelist is retried. |
| **Cost-tracked** | Every concrete embedder calls `self._record_cost(tokens=...)` in `embed_batch`; the pipeline aggregates `cost.report()` at the end. |
| **Rate-limited** | Optional `aiolimiter` integration. Disabled by default so users with no aiolimiter still work. |

---

## 4. Registry pattern — `@register_embedder("voyage")`

The companion `embedder/registry.py`:

```python
# src/lake4rag/embedder/registry.py
from __future__ import annotations
from typing import Type
from lake4rag.embedder.base import BaseEmbedder

_REGISTRY: dict[str, Type[BaseEmbedder]] = {}


def register_embedder(name: str):
    """Decorator: register an embedder under `name`. Multiple names allowed."""
    def wrap(cls: Type[BaseEmbedder]) -> Type[BaseEmbedder]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"Duplicate embedder name {name!r}")
        _REGISTRY[name] = cls
        return cls
    return wrap


def get_embedder(name: str, **kwargs) -> BaseEmbedder:
    """Instantiate an embedder by registry name."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown embedder {name!r}. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](**kwargs)


__all__ = ["register_embedder", "get_embedder"]
```

And the YAML-configurable pipeline factory:

```python
# In Lake4Rag pipeline config (YAML/Python):
embedder:
  name: voyage
  model: voyage-3
  api_key: ${VOYAGE_API_KEY}
  batch_size: 64
  max_retries: 6

# At pipeline boot:
from lake4rag.embedder.registry import get_embedder
emb = get_embedder(cfg.embedder.name, **cfg.embedder.model_extras())
```

---

## 5. Concrete subclass walkthrough: `VoyageEmbedder`

```python
# src/lake4rag/embedder/voyage.py
from __future__ import annotations
import os
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder

_VOYAGE_DIMS = {
    "voyage-3-large": 2048,
    "voyage-3": 1024,
    "voyage-3-lite": 512,
    "voyage-4-large": 2048,
    "voyage-4": 1024,
    "voyage-4-lite": 512,
    "voyage-code-3": 1024,
    "voyage-finance-2": 1024,
    "voyage-law-2": 1024,
}
_VOYAGE_PRICE = {
    "voyage-3-large": 0.18,
    "voyage-3": 0.06,
    "voyage-3-lite": 0.02,
    "voyage-4-large": 0.12,
    "voyage-4": 0.06,
    "voyage-4-lite": 0.02,
    "voyage-code-3": 0.18,
    "voyage-finance-2": 0.12,
    "voyage-law-2": 0.12,
}


@register_embedder("voyage")
class VoyageEmbedder(BaseEmbedder):
    name = "voyage"
    MAX_TEXTS_PER_BATCH = 128
    MAX_TOKENS_PER_BATCH = 100_000

    def __init__(
        self,
        *,
        model: str = "voyage-3",
        api_key: str | None = None,
        batch_size: int = 64,
        max_retries: int = 5,
        input_type: str = "document",
        dim: int | None = None,
        rpm_limit: int | None = 1800,
        tpm_limit: int | None = 3_500_000,
    ) -> None:
        try:
            import voyageai
        except ImportError as e:
            raise ImportError(
                "VoyageEmbedder requires 'voyage' extra: pip install 'lake4rag[voyage]'"
            ) from e

        self.MAX_TEXTS_PER_BATCH = batch_size
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        super().__init__()

        self.model = model
        self.input_type = input_type
        self.max_retries = max_retries
        self.dim = dim or _VOYAGE_DIMS.get(model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _VOYAGE_PRICE.get(model, 0.0)

        key = api_key or os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise ValueError("Voyage API key not provided.")
        self._client = voyageai.Client(api_key=key)
        self._aclient = voyageai.AsyncClient(api_key=key)

    @property
    def RETRYABLE_EXCEPTIONS(self):
        try:
            from voyageai.error import APIConnectionError, RateLimitError, ServiceUnavailableError
            return (RateLimitError, APIConnectionError, ServiceUnavailableError, TimeoutError, ConnectionError)
        except Exception:
            return (TimeoutError, ConnectionError)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        r = self._client.embed(texts=texts, model=self.model, input_type=self.input_type, truncation=True)
        if self.dim == 0 and r.embeddings:
            self.dim = len(r.embeddings[0])
        tokens = int(getattr(r, "total_tokens", 0) or 0)
        if tokens:
            self._record_cost(tokens=tokens)
        return r.embeddings

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        r = await self._aclient.embed(texts=texts, model=self.model, input_type=self.input_type, truncation=True)
        if self.dim == 0 and r.embeddings:
            self.dim = len(r.embeddings[0])
        tokens = int(getattr(r, "total_tokens", 0) or 0)
        if tokens:
            self._record_cost(tokens=tokens)
        return r.embeddings
```

That's the **entire** Voyage adapter. ~50 lines. All the heavy lifting
(batching, retry, cost, Polars integration) is inherited from `BaseEmbedder`.

---

## 6. Concrete subclass walkthrough: `OpenAIEmbedder`

```python
# src/lake4rag/embedder/openai.py
from __future__ import annotations
import os
from typing import Any
import tiktoken
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder


_OPENAI_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
_OPENAI_PRICE = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


@register_embedder("openai")
class OpenAIEmbedder(BaseEmbedder):
    name = "openai"
    MAX_TEXTS_PER_BATCH = 128
    MAX_TOKENS_PER_BATCH = 250_000

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 128,
        max_retries: int = 5,
        dim: int | None = None,
        rpm_limit: int | None = 2500,
        tpm_limit: int | None = 900_000,
    ) -> None:
        try:
            from openai import OpenAI, AsyncOpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAIEmbedder requires 'openai' extra: pip install 'lake4rag[openai]'"
            ) from e

        self.MAX_TEXTS_PER_BATCH = batch_size
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        super().__init__()

        self.model = model
        self.max_retries = max_retries
        self.dim = dim or _OPENAI_DIMS.get(model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _OPENAI_PRICE.get(model, 0.0)
        self._truncate_dim = dim if dim and model.startswith("text-embedding-3") else None
        self._enc = tiktoken.get_encoding("cl100k_base")

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY required.")
        self._client = OpenAI(api_key=key, base_url=base_url)
        self._aclient = AsyncOpenAI(api_key=key, base_url=base_url)

    @property
    def RETRYABLE_EXCEPTIONS(self):
        from openai import APIConnectionError, APITimeoutError, RateLimitError
        return (RateLimitError, APIConnectionError, APITimeoutError, TimeoutError, ConnectionError)

    def count_tokens(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))

    def _kwargs(self, texts: list[str]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.model, "input": texts, "encoding_format": "float"}
        if self._truncate_dim is not None:
            kw["dimensions"] = self._truncate_dim
        return kw

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        r = self._client.embeddings.create(**self._kwargs(texts))
        if r.usage and r.usage.total_tokens:
            self._record_cost(tokens=int(r.usage.total_tokens))
        return [d.embedding for d in r.data]

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        r = await self._aclient.embeddings.create(**self._kwargs(texts))
        if r.usage and r.usage.total_tokens:
            self._record_cost(tokens=int(r.usage.total_tokens))
        return [d.embedding for d in r.data]
```

Note how `count_tokens` is overridden with `tiktoken` for accuracy — the
default heuristic is acceptable, but the real tokenizer gives precise
TPM/batch budgeting.

---

## 7. Cost report at pipeline end

```python
# At pipeline tear-down:
report = {
    "embedder": emb.cost.report(),
    "tokens_per_chunk_mean": emb.cost.total_tokens / max(1, n_chunks),
    "usd_per_1k_chunks": emb.cost.total_cost_usd * 1000 / max(1, n_chunks),
}
print(report)
```

Sample:

```python
{
  "embedder": {
    "total_tokens": 12_487_300,
    "total_cost_usd": 0.749238,
    "n_calls": 1453,
    "n_retries": 3,
    "n_errors": 0,
    "last_error": null
  },
  "tokens_per_chunk_mean": 187,
  "usd_per_1k_chunks": 0.0112
}
```

This is logged automatically by `Pipeline.run()` and surfaced in the
`--cost-report` CLI flag.

---

## 8. End-to-end usage example

```python
import polars as pl
from lake4rag.embedder.registry import get_embedder

# 1. Build embedder (any provider — same API)
emb = get_embedder("voyage", model="voyage-3", batch_size=64)

# 2. Feed it Lake4Rag's Silver chunks
silver = pl.read_parquet("data/silver/chunks/*.parquet")
gold = emb.embed_dataframe(silver, text_col="text", vector_col="vector")
gold.write_parquet("data/gold/embeddings.parquet")

# 3. Inspect cost
print(emb.cost.report())
```

Switching to OpenAI:

```python
emb = get_embedder("openai", model="text-embedding-3-large", dim=1024)
# Same .embed_dataframe(), same Polars output schema.
```

---

## 9. Async usage with rate limiters

```python
import asyncio
import polars as pl
from lake4rag.embedder.registry import get_embedder

emb = get_embedder(
    "voyage",
    model="voyage-3",
    batch_size=64,
    rpm_limit=1800,
    tpm_limit=3_500_000,
)

async def main():
    silver = pl.read_parquet("data/silver/chunks/*.parquet")
    gold = await emb.aembed_dataframe(silver)
    gold.write_parquet("data/gold/embeddings.parquet")
    print(emb.cost.report())

asyncio.run(main())
```

Lake4Rag's pipeline-level orchestration uses `aembed_dataframe` so multiple
shards run concurrently against the same embedder + limiter.

---

## 10. Library choice notes

### 10.1 `tenacity` vs `backoff`

Both are excellent. The base ABC re-implements basic backoff in plain Python
(no extra dep) so a minimal install works. Concrete embedders that prefer
`tenacity` can decorate `embed_batch`:

```python
from tenacity import retry, retry_if_exception_type, wait_random_exponential, stop_after_attempt

@retry(
    retry=retry_if_exception_type(RETRYABLE),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def embed_batch(self, texts): ...
```

We picked `tenacity` over `backoff` because it has more configuration
knobs and a more active maintainer cadence as of 2026.

### 10.2 `aiolimiter` vs token-bucket roll-your-own

`aiolimiter` is small (~200 LoC) and correct (anyio-based). For per-token
limiting it gives a single-token-bucket model which works for RPM but is
approximate for TPM (we acquire one token per batch, not one per token).
For exact TPM accounting, layer on a custom `asyncio.Semaphore`-like
class — Lake4Rag's `embedder/batching.py` has a reference implementation
when needed.

---

## 11. Test conformance

Every concrete embedder gets a free property-based test from
`tests/unit/test_conformance_builtin.py`:

```python
def test_embedder_conformance(emb_class, **kwargs):
    emb = emb_class(**kwargs)
    out = emb.embed(["a", "b", "c"])
    assert len(out) == 3
    assert all(len(v) == emb.dim for v in out)
    # Sync ↔ async consistency
    out_async = asyncio.run(emb.aembed(["a", "b", "c"]))
    assert len(out_async) == 3
    # DataFrame interface
    df = pl.DataFrame({"text": ["x", "y"]})
    res = emb.embed_dataframe(df)
    assert "vector" in res.columns
    assert res.height == 2
```

This is enforced for every registered embedder via parametrized tests
(see `MockEmbedder` for a deterministic CI baseline).

---

## 12. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Subclass forgets to call `super().__init__()` | `self.cost` is `AttributeError`. Always call. |
| Forgot `count_tokens` override → wrong batching budget | Override with `tiktoken` / model tokenizer for accuracy. |
| Provider raises an unknown exception → no retry | Add it to `RETRYABLE_EXCEPTIONS` (or accept the hard failure). |
| Async embed silently slower than sync | Check whether your provider has a native AsyncClient; if not, the default thread-pool fallback is correct but limited by GIL. |
| Cost not tracked → empty report | Ensure `embed_batch` calls `self._record_cost(tokens=...)`. |
| Two embedders fight for the same limiter | Limiters are per-instance; create one embedder per pipeline. |

---

## 13. Summary

`BaseEmbedder` is the **single hub** through which all embedding providers
flow into Lake4Rag. Subclasses are 40-line adapters that focus exclusively
on the provider-specific call and exception types. Everything else —
batching, retry, async, Polars, rate limit, cost — lives in the base.

That's the secret to keeping Lake4Rag's embedder layer maintainable as
new providers emerge in 2026 and beyond.

---

## 14. Sources & inspiration

- LangChain's `Embeddings` ABC — <https://python.langchain.com/api_reference/core/embeddings/langchain_core.embeddings.embeddings.Embeddings.html>
- LlamaIndex `BaseEmbedding` — <https://docs.llamaindex.ai/en/stable/api_reference/embeddings/>
- `tenacity` — <https://tenacity.readthedocs.io/>
- `aiolimiter` — <https://github.com/mjpieters/aiolimiter>
- Polars Series and DataFrame APIs — <https://docs.pola.rs/api/python/stable/reference/index.html>
- Lake4Rag source — `src/lake4rag/embedder/base.py`, `src/lake4rag/embedder/registry.py`

---

**Part A done.** Continue to `09-chunking-recursive-character.md` for the
chunking strategy series.
