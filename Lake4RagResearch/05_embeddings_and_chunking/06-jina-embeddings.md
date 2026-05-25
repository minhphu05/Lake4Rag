# 06 — Jina AI Embeddings

> **TL;DR for Lake4Rag**: Jina AI offers some of the best **long-context**
> embedding models on the market — `jina-embeddings-v4` has a 32k-token
> context window — and is competitively priced at **$0.05 per 1M tokens**,
> with multilingual support (29 languages) and a multimodal v4 variant
> that handles text + images in a single vector space. Jina was acquired
> by Elastic in 2025, which adds enterprise credibility and tighter
> integration with Elasticsearch.

**API docs**: <https://jina.ai/embeddings>
**Model cards**: <https://huggingface.co/jinaai>
**API console**: <https://jina.ai/?sui=apikey>

---

## 1. Why Jina matters for Lake4Rag

| Capability | Why it matters |
| --- | --- |
| **32k context (v4)** | Skip aggressive chunking on long documents (legal opinions, research papers). |
| **Late chunking** | Jina's API natively supports a "late chunking" mode where text is encoded as a single forward pass but then split into chunk embeddings — preserves full-document context. |
| **Multilingual (29 langs)** | Strong on Western Europe + East Asia; weaker on Vietnamese than `bge-m3` but still passable. |
| **Multimodal (v4)** | Single vector space for text + images. |
| **Matryoshka dims** | 128–2048 dim configurable per call. |
| **Cheap** | $0.05/1M is the lowest among top-tier API embedders. |
| **Open-weights small variants** | `jina-embeddings-v3-small` is on HF Hub for self-host. |
| **Elastic integration** | Native skill in Elasticsearch / Elastic Search. |

---

## 2. Model line-up (2026)

| Model | Default dim | Configurable dim | Context | Modalities | Languages | Price /1M |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| `jina-embeddings-v4` | 2048 | 128–2048 | **32,768** | Text + image | 29 | **$0.05** |
| `jina-embeddings-v3` | 1024 | 32–1024 | 8,192 | Text | 89 | $0.05 |
| `jina-embeddings-v3-small` (open) | 512 | n/a | 8,192 | Text | 89 | Free (self-host) |
| `jina-clip-v2` (multimodal) | 1024 | n/a | text 512 / image | Text + image | 89 | $0.05 |
| `jina-reranker-v3` | (reranker) | n/a | 8,192 | Text | multilingual | $1/1k searches |

### 2.1 Jina v4 highlights

- **3.8B parameters** (large for an embedder, but cloud-hosted so you don't care)
- **2048 default dim** (Matryoshka — truncate to 128 / 256 / 512 / 1024 freely)
- **32k context** (4× v3, 4× OpenAI)
- **Late chunking support** (native)
- **Image + text in one model** (vector space shared with `jina-clip-v2`)

---

## 3. Install & auth

```bash
pip install -U requests httpx tenacity
# No official Python SDK — use the REST API. (Jina maintains JS/TS only.)
```

```python
import os
os.environ["JINA_API_KEY"] = "jina_..."   # https://jina.ai/?sui=apikey
```

---

## 4. The basic call (REST API)

```python
import os
import requests

resp = requests.post(
    "https://api.jina.ai/v1/embeddings",
    headers={
        "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
        "Content-Type": "application/json",
    },
    json={
        "model": "jina-embeddings-v3",
        "task": "retrieval.passage",   # IMPORTANT: see §5 below
        "dimensions": 1024,             # Matryoshka truncation
        "embedding_type": "float",      # "float", "base64", "binary", "ubinary"
        "input": [
            "Polars is fast.",
            "Lake4Rag is stateful.",
        ],
    },
    timeout=60,
)
resp.raise_for_status()
data = resp.json()
print(len(data["data"]))                  # 2
print(len(data["data"][0]["embedding"]))   # 1024
print(data["usage"]["total_tokens"])
```

The response shape mirrors OpenAI's: `data[]` with `embedding`, `index`,
`object`; `usage` with `total_tokens`.

---

## 5. The `task` field — DON'T skip this

Like Voyage and Cohere, Jina's models are **asymmetric** — pick the right
task or lose 4–6 retrieval points:

| `task` value | When to use |
| --- | --- |
| `retrieval.passage` | Indexing-time, document/chunk embeddings |
| `retrieval.query` | Search-time, user query embeddings |
| `text-matching` | Symmetric similarity (clustering, dedup) |
| `classification` | Embeddings fed to a downstream classifier |
| `separation` | Embeddings for clustering |

```python
# Index time:
{"task": "retrieval.passage", "input": ["chunk 1", "chunk 2", ...]}
# Query time:
{"task": "retrieval.query", "input": ["what is the Q3 revenue?"]}
```

---

## 6. Late chunking (Jina's killer feature)

Standard pipelines:

```
[doc] → split into chunks → embed each chunk independently
```

Late chunking:

```
[doc] → tokenize FULL doc → run one forward pass → split token-level vectors → pool per chunk
```

The advantage: each chunk embedding **incorporates full-document context**.
A chunk that mentions "the company" knows which company because the encoder
saw the whole document.

Native API support:

```python
resp = requests.post(
    "https://api.jina.ai/v1/embeddings",
    headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
    json={
        "model": "jina-embeddings-v3",
        "task": "retrieval.passage",
        "late_chunking": True,         # ← the magic flag
        "input": [full_document_text],   # send the WHOLE doc
    },
)
# Response.data has multiple chunk vectors per input document.
```

This addresses the same problem as Anthropic's contextual retrieval —
but for free, in one API call (see `13-chunking-best-practices.md`).

> Source: <https://jina.ai/news/late-chunking-in-long-context-embedding-models/>

---

## 7. Multimodal (v4 only)

```python
import base64

with open("diagram.png", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("ascii")

resp = requests.post(
    "https://api.jina.ai/v1/embeddings",
    headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
    json={
        "model": "jina-embeddings-v4",
        "task": "retrieval.passage",
        "input": [
            {"text": "A diagram of the Lake4Rag pipeline architecture."},
            {"image": img_b64},      # or {"url": "https://..."}
        ],
        "dimensions": 1024,
    },
)
```

The text-vs-image vectors live in the same space, so a text query can
retrieve images and vice versa.

---

## 8. Async, retry, smart batching

There's no official async SDK — use `httpx` or `aiohttp`. Lake4Rag's
`JinaEmbedder` uses `httpx.AsyncClient`:

```python
from __future__ import annotations
import asyncio
import os
from typing import Iterable

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

URL = "https://api.jina.ai/v1/embeddings"
MODEL = "jina-embeddings-v3"
RETRYABLE = (httpx.HTTPStatusError, httpx.ReadTimeout, httpx.ConnectError, httpx.ConnectTimeout)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def smart_batch(texts: list[str], max_inputs: int = 128, max_tokens: int = 200_000) -> Iterable[list[str]]:
    cur, cur_tok = [], 0
    for t in texts:
        n = _approx_tokens(t)
        if cur and (len(cur) >= max_inputs or cur_tok + n > max_tokens):
            yield cur
            cur, cur_tok = [], 0
        cur.append(t)
        cur_tok += n
    if cur:
        yield cur


def _should_retry(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, RETRYABLE)


@retry(
    retry=lambda rs: _should_retry(rs.outcome.exception()),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _aembed(client: httpx.AsyncClient, batch: list[str], dim: int) -> list[list[float]]:
    r = await client.post(
        URL,
        json={
            "model": MODEL,
            "task": "retrieval.passage",
            "dimensions": dim,
            "input": batch,
        },
        timeout=60.0,
    )
    r.raise_for_status()
    payload = r.json()
    return [d["embedding"] for d in payload["data"]]


async def embed_jina(texts: list[str], *, dim: int = 1024) -> list[list[float]]:
    headers = {"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"}
    async with httpx.AsyncClient(headers=headers, http2=True) as client:
        batches = list(smart_batch(texts))
        coros = [_aembed(client, b, dim) for b in batches]
        out: list[list[float]] = []
        for r in await asyncio.gather(*coros):
            out.extend(r)
        return out
```

---

## 9. Rate limits

> Source: <https://jina.ai/embeddings/#apiform> (sliding tier table)

| Plan | RPM | TPM |
| --- | ---: | ---: |
| Trial | 500 | 1,000,000 |
| Production | **2,000** | **8,000,000** |
| Enterprise | Custom | Custom |

Trial keys come with 10M free tokens. Production keys are pay-as-you-go.

### 9.1 Batch limits per call

- Up to **2,048 inputs** per request
- Up to **8,192 tokens** per input (v3), **32,768 tokens** (v4)
- Total payload should stay under ~10 MB

---

## 10. Lake4Rag `JinaEmbedder` class

```python
from __future__ import annotations
import os
from typing import Literal

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential


_JINA_DIMS = {
    "jina-embeddings-v4": 2048,
    "jina-embeddings-v3": 1024,
    "jina-clip-v2": 1024,
}
_JINA_PRICE = {
    "jina-embeddings-v4": 0.05,
    "jina-embeddings-v3": 0.05,
    "jina-clip-v2": 0.05,
}


class JinaEmbedder:
    name = "jina"
    RETRYABLE_EXCEPTIONS = (
        httpx.HTTPStatusError,
        httpx.ReadTimeout,
        httpx.ConnectError,
        httpx.ConnectTimeout,
        TimeoutError,
        ConnectionError,
    )

    def __init__(
        self,
        *,
        model: str = "jina-embeddings-v3",
        api_key: str | None = None,
        task: Literal[
            "retrieval.passage", "retrieval.query", "text-matching",
            "classification", "separation",
        ] = "retrieval.passage",
        dim: int | None = None,
        late_chunking: bool = False,
        embedding_type: Literal["float", "base64", "binary", "ubinary"] = "float",
        batch_size: int = 128,
        max_retries: int = 5,
    ) -> None:
        key = api_key or os.environ.get("JINA_API_KEY")
        if not key:
            raise ValueError("Jina API key not provided.")
        self.model = model
        self.task = task
        self.dim = dim or _JINA_DIMS.get(model, 0)
        self.late_chunking = late_chunking
        self.embedding_type = embedding_type
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.PRICE_PER_1M_TOKENS_USD = _JINA_PRICE.get(model, 0.05)
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def _body(self, texts: list[str], task_override: str | None = None) -> dict:
        body = {
            "model": self.model,
            "task": task_override or self.task,
            "embedding_type": self.embedding_type,
            "input": texts,
        }
        if self.dim:
            body["dimensions"] = self.dim
        if self.late_chunking:
            body["late_chunking"] = True
        return body

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        with httpx.Client(timeout=60.0, headers=self._headers) as client:
            r = client.post("https://api.jina.ai/v1/embeddings", json=self._body(texts))
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=60.0, headers=self._headers, http2=True) as client:
            r = await client.post("https://api.jina.ai/v1/embeddings", json=self._body(texts))
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        with httpx.Client(timeout=60.0, headers=self._headers) as client:
            r = client.post(
                "https://api.jina.ai/v1/embeddings",
                json=self._body(texts, task_override="retrieval.query"),
            )
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]
```

---

## 11. End-to-end example with Polars

```python
import os
import polars as pl

df = pl.DataFrame({
    "doc_id": [f"d{i}" for i in range(3)],
    "text": [
        "Jina's late chunking encodes the full doc before splitting.",
        "Voyage was acquired by MongoDB; Jina by Elastic.",
        "32k context lets you skip aggressive chunking.",
    ],
})

emb = JinaEmbedder(model="jina-embeddings-v3", dim=1024)
vecs = emb.embed_batch(df["text"].to_list())
out = df.with_columns(pl.Series("vector", vecs))
print(out)
print("dim:", emb.dim)
```

---

## 12. Suitability for Lake4Rag

1. **Long-context default** — `jina-embeddings-v3` when chunks are ≥1k
   tokens. 8k context comfortably fits any reasonable chunk.
2. **Very long documents (>10k tokens)** — `jina-embeddings-v4` (32k context).
3. **Cost-optimised default** — $0.05/1M is the cheapest top-tier API.
4. **Late chunking** — turn this on when documents have strong
   intra-doc reference structure (legal case law, narrative fiction,
   technical specifications with cross-references).
5. **Multimodal** — `jina-embeddings-v4` for PDF + image RAG.

Caveats:
- Vietnamese support exists but is weaker than `bge-m3`. Prefer `bge-m3`
  for Vietnamese-heavy corpora.
- No native Python SDK, only REST. Lake4Rag's `httpx`-based wrapper is the
  recommended path.

---

## 13. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Forgot `task` field | Loses 4–6 MTEB points. Always set `retrieval.passage` for indexing. |
| Sending one big string instead of pre-chunked list | Use `late_chunking=true` if you want full-doc context; otherwise pre-chunk yourself. |
| HTTPX timeout < 60s on long inputs | Bump to 120s for 32k-context calls. |
| Trying to use OpenAI SDK | Jina is **not** OpenAI-compatible — different URL and request shape. |
| Mixing `embedding_type=float` and `embedding_type=binary` in one index | Pick one per index. |

---

## 14. Sources

- Jina Embeddings API — <https://jina.ai/embeddings>
- Jina v4 announcement — <https://jina.ai/news/jina-embeddings-v4-universal-embeddings-for-multimodal-multilingual-retrieval/>
- Late chunking explainer — <https://jina.ai/news/late-chunking-in-long-context-embedding-models/>
- Model card v3 — <https://huggingface.co/jinaai/jina-embeddings-v3>
- Model card v4 — <https://huggingface.co/jinaai/jina-embeddings-v4>
- Pricing — <https://jina.ai/embeddings/#apiform>

---

**Next**: `07-huggingface-tei.md` for the self-hosted production server,
then `08-embedder-interface-design.md` for the unified ABC.
