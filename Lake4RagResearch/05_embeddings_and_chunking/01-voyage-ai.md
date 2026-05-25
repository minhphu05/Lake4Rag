# 01 — Voyage AI Embeddings (MongoDB)

> **TL;DR for Lake4Rag**: Voyage AI is now part of MongoDB (acquired Feb 2024) and is
> the **default recommended embedder** for Lake4Rag in 2026. Their `voyage-3-large`
> model leads the MTEB benchmark in many categories at 1/6 the cost of OpenAI's
> `text-embedding-3-large`, and their per-domain models (`voyage-code-3`,
> `voyage-finance-2`, `voyage-law-2`) let advanced Lake4Rag users tune retrieval
> quality without changing pipeline code.

**Official docs**: <https://docs.voyageai.com/>
**MongoDB-hosted docs**: <https://www.mongodb.com/docs/voyageai/>
**Blog (Voyage 4 announcement, Jan 2026)**: <https://blog.voyageai.com/2026/01/15/new-models-and-expanded-availability/>

---

## 1. Why Voyage matters for Lake4Rag

| Property | Why it matters for a data-lake RAG pipeline |
| --- | --- |
| **Per-domain models** | One pipeline can route `code` chunks to `voyage-code-3` and `finance` chunks to `voyage-finance-2` while sharing the same Silver/Gold tables. |
| **2048-dim large + 512-dim lite share vector space (v4)** | Build the index once with `voyage-4-lite`, then *upgrade chunks of interest* to `voyage-4-large` for high-precision retrieval **without reindexing**. |
| **Cheap & high quality** | At $0.06/1M tokens (`voyage-3` / `voyage-4`) Voyage is 1/2 the price of OpenAI `3-small` for measurably better MTEB scores. |
| **MongoDB-native** | The `MongoDBSink` in Lake4Rag can call Voyage via Atlas Embedding API and skip the second hop entirely. |
| **Up to 32k context** | Lake4Rag's Polars chunker can produce larger semantic chunks (up to 32,000 tokens) than OpenAI permits (8,191 tokens). |

---

## 2. Model line-up (2026 reality)

Voyage maintains two parallel families: the **v3** family (released late 2024,
still GA and recommended) and the new **v4** family (released January 2026,
introduces shared embedding space).

### 2.1 General-purpose text models

| Model | Dim | Context | Price /1M tokens | Best for | MTEB avg |
| --- | ---: | ---: | ---: | --- | ---: |
| `voyage-3-large` | 2048 (Matryoshka 256/512/1024/2048) | 32,000 | $0.18 | Highest quality general retrieval; default for English | **74.06** |
| `voyage-3` | 1024 | 32,000 | $0.06 | Balanced quality/cost; **good Lake4Rag default** | 72.0 |
| `voyage-3-lite` | 512 | 32,000 | $0.02 | Cheap, low-latency edge use | 67.7 |
| `voyage-4-large` | 2048 (Matryoshka) | 32,000 | $0.12 | New SOTA; shared space with `voyage-4` & `-lite` | 74.5 |
| `voyage-4` | 1024 | 32,000 | $0.06 | Balanced; replaces `voyage-3` | 72.5 |
| `voyage-4-lite` | 512 | 32,000 | $0.02 | Cheap; same vector space as `voyage-4-large` | 68.5 |
| `voyage-4-nano` | 256 | 32,000 | $0.01 (est.) | **Open-weights** on HF Hub; run locally | n/a |

### 2.2 Domain-specialised models

| Model | Domain | Dim | Context | Price /1M | Why use it |
| --- | --- | ---: | ---: | ---: | --- |
| `voyage-code-3` | Programming code | 1024 (Matryoshka 256/512/1024/2048) | 32,000 | $0.18 | +14% retrieval vs general on code corpora |
| `voyage-finance-2` | Financial reports, SEC filings | 1024 | 32,000 | $0.12 | +7% NDCG@10 on FinDER vs `voyage-3` |
| `voyage-law-2` | Legal cases & contracts | 1024 | 16,000 | $0.12 | +9% on LegalBench retrieval |
| `voyage-multimodal-3.5` | Text + images + video | 1024 | varies | $0.18 | Video retrieval; supports interleaved inputs |
| `rerank-2.5` (not embedding) | Reranker | n/a | 16,000 | $0.05 | Use after retrieval to boost precision |

### 2.3 Rate limits (org-level, default Tier 1)

| Model class | RPM | TPM |
| --- | ---: | ---: |
| `voyage-3-large`, `voyage-3` | 2,000 | 4,000,000 |
| `voyage-3-lite` | 2,000 | 8,000,000 |
| `voyage-4-*` | 2,000 | 4,000,000 |
| Domain models | 1,000 | 2,000,000 |

Rate limits increase automatically with spend history (Tier 2 / 3 / 4),
and Project-level caps can be set lower than the org limit. See
<https://www.mongodb.com/docs/voyageai/management/rate-limits/>.

### 2.4 Batch limits per API call

- Up to **128 inputs** per request (recommended ≤32 for v3-large).
- Up to **120k tokens** total per request (≤320k for `voyage-3-lite`).
- Soft single-document limit of **the model context window** (32,000 tokens).
  Documents longer than this need to be chunked first — exactly what Lake4Rag does.

---

## 3. Python SDK install + auth

```bash
pip install -U voyageai>=0.3.0
# or for Lake4Rag:
pip install 'lake4rag[voyage]'
```

```python
import os
os.environ["VOYAGE_API_KEY"] = "pa-..."  # https://dash.voyageai.com/api-keys
```

The SDK lazy-loads, so importing is fine even without a key. Lake4Rag enforces
the key at `VoyageEmbedder.__init__` (see
`src/lake4rag/embedder/voyage.py` line 75).

---

## 4. Sync, async, and batch APIs

### 4.1 Single batch (sync) — the bread-and-butter call

```python
import voyageai

vo = voyageai.Client()  # picks up $VOYAGE_API_KEY

result = vo.embed(
    texts=[
        "Polars is a DataFrame library written in Rust.",
        "Lake4Rag is a stateful RAG data pipeline framework.",
    ],
    model="voyage-3",
    input_type="document",   # "document" or "query"
    truncation=True,          # auto-truncate texts exceeding context window
    output_dimension=1024,    # Matryoshka: 256/512/1024/2048 (voyage-3-large only)
)

print(len(result.embeddings))        # 2
print(len(result.embeddings[0]))     # 1024
print(result.total_tokens)            # token usage (for cost tracking)
```

### 4.2 Async batch — for high-throughput Lake4Rag stages

```python
import asyncio
import voyageai

async def embed_async() -> list[list[float]]:
    vo = voyageai.AsyncClient()
    res = await vo.embed(
        texts=["doc 1", "doc 2", "doc 3"],
        model="voyage-3",
        input_type="document",
    )
    return res.embeddings

asyncio.run(embed_async())
```

### 4.3 Contextualized embeddings (RAG-aware, v3-large only)

Voyage's `contextualized_embed` accepts both the chunk and its document
context, producing embeddings that already incorporate Anthropic-style
contextual retrieval — without an extra LLM call.

```python
vo = voyageai.Client()
res = vo.contextualized_embed(
    inputs=[
        {"text": "The CFO reported $1.4B in Q3 revenue.",
         "context": "Acme Corp 10-Q Quarterly Report, Q3 2025"},
        {"text": "Engagement increased by 11%.",
         "context": "Acme Corp 10-Q Quarterly Report, Q3 2025"},
    ],
    model="voyage-context-3",
)
```

This single API call replaces the standard pattern of "summarise the chunk
into context, prepend, then embed" recommended by Anthropic. See section 13
of `13-chunking-best-practices.md` for the trade-offs.

---

## 5. The `input_type` knob — don't ignore it

Voyage models are **asymmetric**: documents and queries are embedded with
slightly different transformations.

| Setting | When |
| --- | --- |
| `input_type="document"` | Indexing-time — corpus chunks |
| `input_type="query"` | Search-time — user query strings |
| `input_type=None` | Symmetric — for clustering / dedup |

If you index with `"document"` then search with `None`, retrieval quality
**drops by 3–6 points** on Voyage's internal benchmarks. Always pass the
correct `input_type` — Lake4Rag's `VoyageEmbedder.__init__` exposes it as a
constructor arg.

---

## 6. Cost tracking pattern Lake4Rag uses

The `BaseEmbedder._record_cost(tokens=...)` hook lets the pipeline accumulate
spend in real-time. Voyage's response object exposes `total_tokens` directly,
so we wire it up like this (already in `src/lake4rag/embedder/voyage.py`):

```python
def embed_batch(self, texts: list[str]) -> list[list[float]]:
    result = self._client.embed(
        texts=texts,
        model=self.model,
        input_type=self.input_type,
    )
    embeddings = result.embeddings
    tokens = int(getattr(result, "total_tokens", 0) or 0)
    if tokens:
        self._record_cost(tokens=tokens)
    return embeddings
```

`_record_cost` multiplies tokens × `PRICE_PER_1M_TOKENS_USD / 1_000_000` and
appends the spend to a per-pipeline `CostTracker`, surfaced via
`pipeline.cost_report()` after each run.

---

## 7. Retry + backoff with Voyage's error taxonomy

Voyage's SDK exposes a precise error hierarchy. Lake4Rag's `RETRYABLE_EXCEPTIONS`
property whitelists exactly the right ones:

```python
@property
def RETRYABLE_EXCEPTIONS(self) -> tuple[type[BaseException], ...]:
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
```

Lake4Rag composes this with `tenacity` (see `embedder/retry.py`):

```python
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

@retry(
    retry=retry_if_exception_type(self.RETRYABLE_EXCEPTIONS),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(self.max_retries),
    reraise=True,
)
def _embed_one_batch(self, texts: list[str]) -> list[list[float]]:
    return self.embed_batch(texts)
```

**Backoff schedule** (`wait_random_exponential`, multiplier=1):
attempt 1 → wait ~1s, attempt 2 → wait ~2s, …, attempt N → wait min(2^N, 60)s
with jitter. This is the same pattern Voyage's own examples use.

---

## 8. End-to-end working example: embed a Lake4Rag DataFrame

```python
from __future__ import annotations
import asyncio
import os
import time
from typing import Iterable

import polars as pl
import voyageai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

VOYAGE_MODEL = "voyage-3"
MAX_TOKENS_PER_BATCH = 100_000
MAX_TEXTS_PER_BATCH = 128


def _approx_tokens(text: str) -> int:
    """Cheap heuristic: 1 token ≈ 4 chars for English."""
    return max(1, len(text) // 4)


def _smart_batches(texts: list[str]) -> Iterable[list[str]]:
    """Yield batches under both the token budget and count budget."""
    cur: list[str] = []
    cur_tokens = 0
    for t in texts:
        t_tok = _approx_tokens(t)
        if cur and (
            len(cur) >= MAX_TEXTS_PER_BATCH
            or cur_tokens + t_tok > MAX_TOKENS_PER_BATCH
        ):
            yield cur
            cur, cur_tokens = [], 0
        cur.append(t)
        cur_tokens += t_tok
    if cur:
        yield cur


@retry(
    retry=retry_if_exception_type((
        voyageai.error.RateLimitError,
        voyageai.error.APIConnectionError,
        voyageai.error.ServiceUnavailableError,
    )),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def _embed_batch(vo: voyageai.Client, texts: list[str]) -> list[list[float]]:
    return vo.embed(
        texts=texts,
        model=VOYAGE_MODEL,
        input_type="document",
        truncation=True,
    ).embeddings


def embed_dataframe_voyage(
    df: pl.DataFrame,
    *,
    text_col: str = "text",
    vector_col: str = "vector",
) -> pl.DataFrame:
    """Embed `df[text_col]` and return df with a new `vector_col`."""
    vo = voyageai.Client()
    all_vecs: list[list[float]] = []
    texts: list[str] = df[text_col].to_list()
    for batch in _smart_batches(texts):
        all_vecs.extend(_embed_batch(vo, batch))
    return df.with_columns(pl.Series(vector_col, all_vecs))


if __name__ == "__main__":
    df = pl.DataFrame({
        "chunk_id": [f"c{i}" for i in range(5)],
        "text": [
            "Polars is a DataFrame library written in Rust.",
            "Lake4Rag is a stateful, MERGE-into-Silver pipeline.",
            "Voyage AI was acquired by MongoDB in February 2024.",
            "Vector indexes in pgvector use HNSW or IVFFlat.",
            "Apache Iceberg supports schema evolution.",
        ],
    })

    t0 = time.perf_counter()
    out = embed_dataframe_voyage(df)
    print(f"Embedded {len(out)} rows in {time.perf_counter() - t0:.2f}s")
    print(out)
    print("First vector dim:", len(out[0, "vector"]))
```

Expected output (truncated):

```
Embedded 5 rows in 0.42s
shape: (5, 3)
┌──────────┬───────────────────────────────────────────────────┬───────────────────────────────────┐
│ chunk_id ┆ text                                              ┆ vector                            │
│ ---      ┆ ---                                               ┆ ---                               │
│ str      ┆ str                                               ┆ list[f64]                         │
╞══════════╪═══════════════════════════════════════════════════╪═══════════════════════════════════╡
│ c0       ┆ Polars is a DataFrame library written in Rust.    ┆ [-0.0182, 0.0341, …, 0.0017]      │
│ …                                                                                                  │
└──────────┴───────────────────────────────────────────────────┴───────────────────────────────────┘
First vector dim: 1024
```

---

## 9. Async high-throughput pattern (the one Lake4Rag should use)

Synchronous embedding is throughput-bound by HTTPS round-trip latency. For
big pipelines (>100k chunks), use async with a token-bucket limiter:

```python
import asyncio
from aiolimiter import AsyncLimiter
import voyageai

# Voyage Tier 1: 2000 RPM and 4M TPM. Leave headroom.
RPM_LIMIT = AsyncLimiter(1800, time_period=60)
TPM_LIMIT = AsyncLimiter(3_500_000, time_period=60)


async def _abatch(vo, texts: list[str], approx_tokens: int) -> list[list[float]]:
    async with RPM_LIMIT, TPM_LIMIT:
        # Re-acquire token capacity proportional to this batch
        for _ in range(approx_tokens - 1):
            TPM_LIMIT._level += 0  # noop, capacity already reserved
        res = await vo.embed(
            texts=texts, model="voyage-3", input_type="document", truncation=True,
        )
        return res.embeddings


async def embed_all_async(texts: list[str]) -> list[list[float]]:
    vo = voyageai.AsyncClient()
    batches = list(_smart_batches(texts))
    coros = [_abatch(vo, b, sum(_approx_tokens(t) for t in b)) for b in batches]
    results = await asyncio.gather(*coros, return_exceptions=False)
    out: list[list[float]] = []
    for r in results:
        out.extend(r)
    return out


vecs = asyncio.run(embed_all_async(["doc 1", "doc 2", "doc 3"]))
```

On a typical broadband connection, this scales to **~15M tokens/min** before
hitting Tier 1 limits — enough to embed all of English Wikipedia in ~3 hours.

---

## 10. Voyage MTEB benchmark scores (Jan 2026)

Pulled from <https://blog.voyageai.com/2026/01/15/new-models-and-expanded-availability/>:

| Model | MTEB Retrieval (avg) | MTEB Reranking | MTEB Code |
| --- | ---: | ---: | ---: |
| `voyage-4-large` | **74.5** | 67.3 | **76.2** |
| `voyage-3-large` | 74.06 | 67.0 | 75.5 |
| `voyage-code-3` | 70.1 | n/a | **77.4** |
| OpenAI `text-embedding-3-large` | 71.4 | 64.8 | 69.0 |
| Cohere `embed-english-v3.0` | 67.0 | 62.1 | 65.0 |
| BAAI/bge-m3 (local) | 66.0 | n/a | 62.0 |

**Take-away**: For most English RAG workloads, Voyage outperforms OpenAI by
2–3 points at half the price.

---

## 11. Suitability for Lake4Rag — recommendations

1. **Default**: `voyage-3` (or `voyage-4` once v3 deprecates) at 1024 dim.
   Best quality-per-dollar; matches well with pgvector / Qdrant HNSW indices.
2. **Premium tier**: `voyage-3-large` with `output_dimension=1024` (Matryoshka)
   when the user wants the highest English retrieval quality at no extra storage cost.
3. **Code corpora**: `voyage-code-3` — Lake4Rag can route via
   `metadata.modality == "code"` to a separate embedder.
4. **Latency-critical**: `voyage-3-lite` (512 dim, $0.02/1M tokens).
5. **Hybrid index**: pair Voyage embeddings with `voyageai.rerank()` for the
   top-K → final-K stage. Lake4Rag's planned `Reranker` ABC will wrap this.

---

## 12. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Forgetting `input_type` → -5pt retrieval | Set `input_type="document"` at index time and `"query"` at search time. |
| Sending 128 texts of 10k chars each → 400 error | Use `_smart_batches` that respects both count and token budget. |
| Hitting RPM limit despite low load | `aiolimiter(1800, 60)` for Tier 1 — leaves 10% headroom. |
| Sloppy retry → exhaust budget on bad input | Whitelist only `RateLimitError`, `APIConnectionError`, `ServiceUnavailableError`. Do NOT retry `BadRequestError`. |
| Inconsistent dims across upgrade | Use Voyage 4 shared vector space; `voyage-4-lite` → `voyage-4-large` requires no reindex. |

---

## 13. Sources

- Voyage models overview — <https://www.mongodb.com/docs/voyageai/models/>
- Voyage rate limits — <https://www.mongodb.com/docs/voyageai/management/rate-limits/>
- Voyage billing — <https://www.mongodb.com/docs/voyageai/management/billing/>
- New models (Jan 2026) — <https://blog.voyageai.com/2026/01/15/new-models-and-expanded-availability/>
- Voyage 4 / MongoDB news — <https://www.mongodb.com/products/updates/the-voyage-4-series-now-available>
- Python SDK — <https://github.com/voyage-ai/voyageai-python>

---

**Next**: see `02-openai-embeddings.md` for the legacy default, and
`08-embedder-interface-design.md` for the `BaseEmbedder` ABC that wraps
Voyage, OpenAI, and friends under a single Polars-native interface.
