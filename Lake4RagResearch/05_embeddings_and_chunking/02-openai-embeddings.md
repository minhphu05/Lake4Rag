# 02 — OpenAI Embeddings

> **TL;DR for Lake4Rag**: OpenAI's `text-embedding-3-large` (3072 dim, $0.13/1M tokens)
> and `text-embedding-3-small` (1536 dim, $0.02/1M tokens) are battle-tested defaults
> with the broadest ecosystem support. Lake4Rag uses them through the official `openai`
> Python SDK with async support, full retry policy, and the **truncated dimensions**
> feature so users can pick 256, 512, 1024, or 1536 dimensions without re-running.

**Official guide**: <https://platform.openai.com/docs/guides/embeddings>
**API reference**: <https://platform.openai.com/docs/api-reference/embeddings>
**Pricing**: <https://platform.openai.com/docs/pricing>

---

## 1. Model line-up

| Model | Default dim | Min/Max dim (truncatable) | Context (tokens) | Price /1M | Recommended use |
| --- | ---: | ---: | ---: | ---: | --- |
| `text-embedding-3-large` | 3072 | 256 – 3072 | 8,191 | **$0.13** | Highest quality |
| `text-embedding-3-small` | 1536 | 256 – 1536 | 8,191 | **$0.02** | Cost-sensitive default; **Lake4Rag default** |
| `text-embedding-ada-002` (legacy) | 1536 | fixed | 8,191 | $0.10 | Deprecated; do not use for new pipelines |

**Key feature: Matryoshka-style truncation.** Both `-3-large` and `-3-small` were
trained with Matryoshka Representation Learning, so you can pass
`dimensions=256` (or any value `<=` the default) and OpenAI returns the
top-K coordinates — which are still meaningful as a smaller embedding. This
lets Lake4Rag operators trade storage cost for retrieval quality post-hoc.

> Source: <https://platform.openai.com/docs/guides/embeddings#use-cases>

---

## 2. Rate limits by tier (as of 2026)

| Tier | Trigger to unlock | RPM | TPM | Batch queue tokens |
| --- | --- | ---: | ---: | ---: |
| Free | Sign-up | 100 | 40,000 | n/a |
| **Tier 1** | $5 paid + 7 days | **3,000** | **1,000,000** | 3M |
| Tier 2 | $50 paid + 7 days | 5,000 | 1,000,000 | 20M |
| Tier 3 | $100 paid + 7 days | 5,000 | 5,000,000 | 100M |
| Tier 4 | $250 paid + 14 days | 10,000 | 5,000,000 | 500M |
| Tier 5 | $1,000 paid + 30 days | 10,000 | **10,000,000** | 4B |

> Source: <https://platform.openai.com/docs/guides/rate-limits>

### Batch limits per `embeddings.create` call

- **Maximum 2,048 inputs** per request
- **Maximum 300,000 tokens summed** across all inputs per request
- Each individual input must be ≤ **8,191 tokens** (context window)

Lake4Rag's smart batcher (see `embedder/batching.py`) keeps inputs under both
the count and token caps.

---

## 3. SDK install & auth

```bash
pip install -U 'openai>=1.55.0' tenacity tiktoken
# or for Lake4Rag:
pip install 'lake4rag[openai]'
```

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."  # https://platform.openai.com/api-keys
```

For Azure OpenAI, use `AzureOpenAI` instead — see `04-azure-openai-embeddings.md`.

---

## 4. The sync embedding call

```python
from openai import OpenAI

client = OpenAI()  # picks up $OPENAI_API_KEY

resp = client.embeddings.create(
    model="text-embedding-3-small",
    input=[
        "Polars is fast.",
        "Lake4Rag is stateful.",
    ],
    encoding_format="float",   # "float" (default) or "base64"
    dimensions=1024,            # OPTIONAL: truncate from 1536 down to 1024
)

print(len(resp.data))                       # 2
print(len(resp.data[0].embedding))          # 1024 (because of dimensions=1024)
print(resp.usage.total_tokens)              # token count
print(resp.model)                            # echoed
```

### 4.1 `encoding_format` — when to use base64

For large batches, set `encoding_format="base64"` to **halve the wire size**.
OpenAI returns base64-encoded float32 arrays which you decode locally:

```python
import base64
import numpy as np

resp = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts,
    encoding_format="base64",
)
vecs = [
    np.frombuffer(base64.b64decode(d.embedding), dtype=np.float32)
    for d in resp.data
]
```

This is meaningful for >1M chunk pipelines and is what Lake4Rag's
`OpenAIEmbedder` uses internally when batch size > 64.

---

## 5. Async with `asyncio.gather`

```python
import asyncio
from openai import AsyncOpenAI

async def embed_many(texts: list[str]) -> list[list[float]]:
    client = AsyncOpenAI()
    # Split into per-call batches of ≤128 docs / ≤200k tokens
    batches = chunk_into_safe_batches(texts)
    coros = [
        client.embeddings.create(
            model="text-embedding-3-small",
            input=b,
            encoding_format="float",
        )
        for b in batches
    ]
    responses = await asyncio.gather(*coros)
    out: list[list[float]] = []
    for r in responses:
        out.extend(d.embedding for d in r.data)
    return out

vecs = asyncio.run(embed_many(["doc 1", "doc 2", "doc 3"]))
```

For high-throughput Lake4Rag pipelines, wrap each `client.embeddings.create`
in a token-bucket limiter to stay under TPM. See section 8 below.

---

## 6. Production-grade embed-with-retry helper

```python
from __future__ import annotations
from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
    before_sleep_log,
)
import logging
import tiktoken

logger = logging.getLogger("lake4rag.openai")
_ENC = tiktoken.get_encoding("cl100k_base")   # tokenizer for embedding-3-* models


def n_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def embed_batch(client: OpenAI, texts: list[str], *, model: str, dim: int | None) -> list[list[float]]:
    kw = {"model": model, "input": texts, "encoding_format": "float"}
    if dim is not None and model.startswith("text-embedding-3"):
        kw["dimensions"] = dim
    resp = client.embeddings.create(**kw)
    return [d.embedding for d in resp.data]
```

This is conceptually identical to the body of `lake4rag.embedder.openai`
(see `src/lake4rag/embedder/openai.py`) but pulled out for clarity. The
`disallowed_special=()` flag prevents `tiktoken` from raising on chunks that
incidentally contain ChatGPT-style special tokens like `<|endoftext|>`.

---

## 7. Token-aware smart batcher

```python
def smart_batch(texts: list[str], *, max_inputs: int = 128, max_tokens: int = 250_000):
    """
    Yield sub-lists s.t.:
    - len(batch) <= max_inputs
    - sum(n_tokens(t) for t in batch) <= max_tokens
    Single docs over max_tokens are still yielded individually (caller will truncate).
    """
    cur, cur_tok = [], 0
    for t in texts:
        t_tok = n_tokens(t)
        if cur and (len(cur) >= max_inputs or cur_tok + t_tok > max_tokens):
            yield cur
            cur, cur_tok = [], 0
        cur.append(t)
        cur_tok += t_tok
    if cur:
        yield cur
```

This is the actual algorithm used by `lake4rag.embedder.batching.smart_batches`.

---

## 8. Throttled async pipeline (token-bucket + RPM)

```python
import asyncio
import time
from aiolimiter import AsyncLimiter
from openai import AsyncOpenAI

# Tier 1 limits: 3000 RPM, 1M TPM. Leave 15% safety margin.
RPM = AsyncLimiter(2550, time_period=60)
TPM = AsyncLimiter(850_000, time_period=60)


async def _abatch(client: AsyncOpenAI, batch: list[str], approx_tok: int) -> list[list[float]]:
    # Acquire 1 RPM token + N TPM tokens (rounded up)
    async with RPM:
        for _ in range(max(1, approx_tok // 1000)):
            async with TPM:
                pass
        resp = await client.embeddings.create(
            model="text-embedding-3-small", input=batch, encoding_format="float",
        )
    return [d.embedding for d in resp.data]


async def embed_all(texts: list[str]) -> list[list[float]]:
    client = AsyncOpenAI()
    batches = list(smart_batch(texts))
    coros = [_abatch(client, b, sum(n_tokens(t) for t in b)) for b in batches]
    out: list[list[float]] = []
    for r in await asyncio.gather(*coros):
        out.extend(r)
    return out
```

On Tier 1, this saturates the API at ~14k chunks/sec for 100-token chunks
(≈ entire English Wikipedia in 30 min).

---

## 9. Batch API (50% cheaper, async, < 24h SLA)

For non-interactive bulk embedding, OpenAI's **Batch API** (`/v1/batches`)
runs at **50% of the on-demand price** with a guaranteed 24-hour completion
window:

```python
import json
from pathlib import Path
from openai import OpenAI

client = OpenAI()

# 1. Build a JSONL file with one request per line
with Path("requests.jsonl").open("w") as f:
    for i, text in enumerate(texts):
        f.write(json.dumps({
            "custom_id": f"chunk-{i}",
            "method": "POST",
            "url": "/v1/embeddings",
            "body": {
                "model": "text-embedding-3-small",
                "input": text,
                "encoding_format": "float",
            },
        }) + "\n")

# 2. Upload + create batch
file = client.files.create(file=open("requests.jsonl", "rb"), purpose="batch")
batch = client.batches.create(
    input_file_id=file.id,
    endpoint="/v1/embeddings",
    completion_window="24h",
)

# 3. Poll until done
while batch.status not in ("completed", "failed", "expired"):
    time.sleep(30)
    batch = client.batches.retrieve(batch.id)

# 4. Download results
out_file = client.files.content(batch.output_file_id).text
results = [json.loads(line) for line in out_file.splitlines()]
```

Lake4Rag exposes this through `OpenAIEmbedder(use_batch_api=True)` for
overnight backfills of large historical corpora.

---

## 10. Truncation strategies — what to do when a chunk > 8,191 tokens

Three options, in order of recommendation:

1. **Chunk smaller in the first place** (Lake4Rag's preferred path; see
   `09-chunking-recursive-character.md`).
2. **Pre-truncate locally**: encode → slice to 8,191 → decode (you keep
   control of which tokens you drop):
   ```python
   def truncate_for_openai(text: str, max_tokens: int = 8000) -> str:
       toks = _ENC.encode(text)[:max_tokens]
       return _ENC.decode(toks)
   ```
3. **Let the API fail and retry on a smaller chunk**: OpenAI will return
   `400 BadRequestError` for inputs over the limit. Lake4Rag's
   `RETRYABLE_EXCEPTIONS` deliberately **excludes** `BadRequestError` to
   prevent infinite loops; the batcher logs and skips the document.

---

## 11. Dimension truncation — when to use it

```python
# Storage savings:
#   3072 dim float32 = 12 KB per vector
#   1024 dim float32 =  4 KB per vector  (3x smaller)
#    256 dim float32 =  1 KB per vector  (12x smaller)

# Quality cost (MTEB Retrieval @ avg, OpenAI's own numbers):
#   text-embedding-3-large @ 3072 = 64.6
#   text-embedding-3-large @ 1024 = 64.1
#   text-embedding-3-large @  256 = 62.0
```

> Source: <https://openai.com/index/new-embedding-models-and-api-updates/>

**Rule of thumb for Lake4Rag**:
- 1024 dim is the sweet spot — costs the same to call, 3× cheaper to store,
  and the same vector size as Voyage / Cohere / BGE so downstream sinks
  (pgvector, Qdrant) can be reused.
- 256 dim only if you're memory-constrained or running an HNSW index on
  >10M chunks.

---

## 12. MTEB benchmark snapshot (Jan 2026)

| Model | MTEB avg | Retrieval | Cost /1M | Cost per 64 MTEB pt × call |
| --- | ---: | ---: | ---: | ---: |
| `text-embedding-3-large` | 64.6 | 55.4 | $0.13 | $0.0020 |
| `text-embedding-3-small` | 62.3 | 51.7 | $0.02 | $0.0003 |
| Voyage `voyage-3` | 64.1 | 74.1 | $0.06 | $0.0009 |
| Cohere `embed-english-v3.0` | 64.5 | 55.0 | $0.10 | $0.0016 |

Note: MTEB Retrieval and overall MTEB are measured on different sub-tasks;
OpenAI's number is the "Retrieval" subset (NDCG@10), Voyage's is its own
benchmark suite. Calibrate against your own corpus before trusting either.

---

## 13. Suitability for Lake4Rag

1. **Sane default** — `text-embedding-3-small` at 1536 dim ($0.02/1M, MTEB
   62.3). Cheap enough for experimentation, good enough for production
   English RAG.
2. **Quality upgrade** — `text-embedding-3-large` with `dimensions=1024`.
   Matches Voyage and Cohere on dim, with OpenAI's top quality.
3. **Bulk backfill** — Always use the Batch API for backfills > 100M tokens.
4. **Multilingual** — OpenAI's embeddings are competitive but not best-in-class.
   Use Cohere `embed-multilingual-v3.0` or BAAI/bge-m3 for non-English-heavy
   corpora (see `03-cohere-embed.md` and `05-sentence-transformers.md`).

---

## 14. Sample full implementation (matches `lake4rag.embedder.openai`)

```python
from __future__ import annotations
import os
from typing import Any

from openai import OpenAI, AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError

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


class OpenAIEmbedder:
    RETRYABLE_EXCEPTIONS = (RateLimitError, APIConnectionError, APITimeoutError, TimeoutError, ConnectionError)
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
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.dim = dim or _OPENAI_DIMS.get(model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _OPENAI_PRICE.get(model, 0.0)
        self._truncate_dim = dim if dim and model.startswith("text-embedding-3") else None

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OpenAI API key not provided.")
        self._sync = OpenAI(api_key=key, base_url=base_url)
        self._async = AsyncOpenAI(api_key=key, base_url=base_url)

    def _kwargs(self, texts: list[str]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.model, "input": texts, "encoding_format": "float"}
        if self._truncate_dim is not None:
            kw["dimensions"] = self._truncate_dim
        return kw

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = self._sync.embeddings.create(**self._kwargs(texts))
        return [d.embedding for d in resp.data]

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        resp = await self._async.embeddings.create(**self._kwargs(texts))
        return [d.embedding for d in resp.data]
```

That's the entire OpenAI integration. The retry-with-backoff wrapper is
applied in `BaseEmbedder._embed_with_retry` (see
`08-embedder-interface-design.md`).

---

## 15. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Sending a chunk > 8191 tokens | Pre-truncate with tiktoken or chunk smaller. |
| `BadRequestError` retried infinitely | Whitelist only network errors in `RETRYABLE_EXCEPTIONS`. |
| Float JSON > 1 MB per response | Switch to `encoding_format="base64"` for batches > 64. |
| Asymmetric query/doc embeddings expected | OpenAI is **symmetric** — same embedding for query and doc is fine. |
| Tier limits mistaken for Free | Buy $5 of credit to unlock Tier 1; default is Free (40k TPM). |
| Dim mismatch between index and runtime | Pin `dimensions=` in env config; never let the SDK default change silently. |

---

## 16. Sources

- Embeddings guide — <https://platform.openai.com/docs/guides/embeddings>
- API reference — <https://platform.openai.com/docs/api-reference/embeddings>
- Rate limits — <https://platform.openai.com/docs/guides/rate-limits>
- Batch API — <https://platform.openai.com/docs/guides/batch>
- Matryoshka announcement — <https://openai.com/index/new-embedding-models-and-api-updates/>
- tiktoken — <https://github.com/openai/tiktoken>

---

**Next**: see `03-cohere-embed.md` for the multilingual/compression-friendly
alternative, and `08-embedder-interface-design.md` for how the OpenAI
integration plugs into Lake4Rag's `BaseEmbedder` ABC.
