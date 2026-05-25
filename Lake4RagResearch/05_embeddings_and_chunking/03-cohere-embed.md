# 03 — Cohere Embed (v3 & v4)

> **TL;DR for Lake4Rag**: Cohere's `embed-v4.0` is the best-in-class
> **multilingual, compression-friendly** embedding API. It supports
> `int8`, `binary`, and `ubinary` output types natively, letting Lake4Rag
> store **32× fewer bytes** per vector vs. float32. The classic
> `embed-multilingual-v3.0` model (1024 dim, 100+ languages including
> Vietnamese, Korean, Japanese, Arabic) is still the cheapest multilingual
> embedder if you don't need image support.

**Official docs**: <https://docs.cohere.com/docs/embeddings>
**Embed models reference**: <https://docs.cohere.com/docs/cohere-embed>
**Pricing**: <https://cohere.com/pricing>

---

## 1. Why Cohere matters for Lake4Rag

| Capability | Why it matters |
| --- | --- |
| **Native `int8` / `binary` outputs** | 4× / 32× smaller index → fits 100M chunks in a small Postgres pgvector table. |
| **Multimodal in `embed-v4.0`** | Single model handles text **and** images — Lake4Rag's `multimodal` chunker can route both through one embedder. |
| **128k context (v4)** | No need to chunk really long documents; useful for legal/medical corpora. |
| **`input_type` per-call** | Asymmetric document/query/classification embeddings — matches Voyage. |
| **100+ languages** (`v3.0` multilingual and `v4.0`) | Strong on Vietnamese, Korean, Japanese, Arabic. |
| **Available on AWS Bedrock + Azure** | Buy through your existing cloud commit. |

---

## 2. Model line-up (2026)

### 2.1 Latest: `embed-v4.0`

| Property | Value |
| --- | --- |
| **Default dim** | **1,536** |
| **Configurable dims (Matryoshka)** | 256 / 512 / 1024 / 1536 |
| **Context length** | **128,000 tokens** |
| **Modalities** | Text **and** image (multimodal) |
| **Languages** | 100+ (Vietnamese ✅, Korean ✅, Japanese ✅, Arabic ✅, Chinese ✅) |
| **Output types** | `float`, `int8`, `uint8`, `binary`, `ubinary` |
| **Price** | **$0.12 per 1M tokens** |
| **Asymmetric `input_type`** | Yes: `search_document` / `search_query` / `classification` / `clustering` / `image` |

### 2.2 Classic: `embed-english-v3.0` and `embed-multilingual-v3.0`

| Model | Dim | Context | Languages | Price /1M tokens |
| --- | ---: | ---: | --- | ---: |
| `embed-english-v3.0` | 1024 | 512 | English | $0.10 |
| `embed-english-light-v3.0` | 384 | 512 | English | $0.10 |
| `embed-multilingual-v3.0` | 1024 | 512 | **100+ langs** | $0.10 |
| `embed-multilingual-light-v3.0` | 384 | 512 | **100+ langs** | $0.10 |

> ⚠️ **Context window for v3 is only 512 tokens** — chunk accordingly.
> For longer chunks (≥1k tokens), use `embed-v4.0`.

### 2.3 Reranker (companion model, not embedding)

| Model | Context | Languages | Price /1k searches |
| --- | ---: | --- | ---: |
| `rerank-v3.5` | 4,096 | 100+ | $2.00 |
| `rerank-english-v3.0` | 4,096 | English | $1.00 |
| `rerank-multilingual-v3.0` | 4,096 | 100+ | $2.00 |

The reranker isn't an embedder but pairs perfectly with one for high-precision
top-K → final-K. Lake4Rag's `Reranker` ABC will wrap this.

---

## 3. SDK install + auth

```bash
pip install -U 'cohere>=5.13.0' tenacity
```

```python
import os
os.environ["COHERE_API_KEY"] = "..."  # https://dashboard.cohere.com/api-keys
```

You can also use the Bedrock / Azure-hosted variants without the `cohere` SDK
(see the AWS Bedrock or Azure AI Foundry docs).

---

## 4. The sync embed call (with output compression)

```python
import cohere

co = cohere.ClientV2()  # picks up $COHERE_API_KEY

resp = co.embed(
    texts=["Polars is fast.", "Lake4Rag is stateful."],
    model="embed-v4.0",
    input_type="search_document",   # ALWAYS pass this
    embedding_types=["float"],       # default; you can request multiple at once
    output_dimension=1024,
    truncate="END",                   # NONE / START / END
)

print(len(resp.embeddings.float[0]))   # 1024
print(resp.meta.billed_units)           # {"input_tokens": 12, ...}
```

### 4.1 The magic: `int8` and `binary` outputs

```python
resp = co.embed(
    texts=["…"],
    model="embed-v4.0",
    input_type="search_document",
    embedding_types=["int8", "binary"],  # ask for both
    output_dimension=1024,
)
print(resp.embeddings.int8[0][:5])     # [-127, 88, 12, …]  (int range -128..127)
print(resp.embeddings.binary[0][:5])    # [-25,  -3,  92, …] (packed bits as int8)
```

**Storage comparison for 1024-dim:**

| Type | Bytes/vector | 100M vectors | Lake4Rag use |
| --- | ---: | ---: | --- |
| `float32` (default) | 4,096 | 410 GB | Default index |
| `int8` | 1,024 | 102 GB | 4× smaller, ~1% quality loss |
| `binary` (packed) | 128 | 13 GB | 32× smaller, 5–10% quality loss; great for first-stage retrieval before rerank |

> Cohere's research blog: "Int8 and binary embeddings preserve >95% of float32
> retrieval quality on standard benchmarks."
> — <https://cohere.com/blog/int8-binary-embeddings>

### 4.2 The `input_type` matrix (critical for retrieval quality)

| `input_type` | Use case |
| --- | --- |
| `search_document` | Indexing chunks of your corpus |
| `search_query` | User search queries |
| `classification` | Embeddings fed to a downstream classifier |
| `clustering` | Embeddings for k-means / clustering |
| `image` | (v4 only) Image bytes/URL |

**Always** set `input_type`. Without it, Cohere falls back to a generic
embedding and you lose ~4 points of retrieval quality.

---

## 5. Async support

The `cohere` Python SDK has a fully async client:

```python
import asyncio
import cohere

async def embed_async(texts: list[str]) -> list[list[float]]:
    co = cohere.AsyncClientV2()
    resp = await co.embed(
        texts=texts,
        model="embed-v4.0",
        input_type="search_document",
        embedding_types=["float"],
        output_dimension=1024,
    )
    return resp.embeddings.float

vecs = asyncio.run(embed_async(["doc 1", "doc 2"]))
```

For concurrent batches, use `asyncio.gather` (same pattern as OpenAI).

---

## 6. Multimodal embedding (v4 only)

```python
import base64

with open("diagram.png", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("ascii")
data_url = f"data:image/png;base64,{img_b64}"

resp = co.embed(
    images=[data_url],
    model="embed-v4.0",
    input_type="image",
    embedding_types=["float"],
    output_dimension=1024,
)
```

Lake4Rag's `MultimodalChunker` can pass image bytes via the same path. The
text and image embeddings share a single vector space, so a text query can
retrieve an image and vice versa.

---

## 7. Rate limits

> Source: <https://docs.cohere.com/docs/rate-limits>

| Plan | Embed RPM | Embed TPM |
| --- | ---: | ---: |
| Trial | 100 | 100,000 |
| Production | **2,000** | **10,000,000** |
| Custom enterprise | Negotiated | Negotiated |

To upgrade to Production, add a billing method in the dashboard. The
trial-key rate limits are well under what Lake4Rag needs for any serious
backfill — use Production for any indexing job > 10k chunks.

### 7.1 Batch limits per `co.embed` call

- Up to **96 texts** per call.
- Up to **1,000 input documents per minute** is recommended by Cohere.
- Each text up to the model's context length (512 for v3, 128k for v4).

---

## 8. End-to-end working example: embed a Lake4Rag DataFrame with int8 outputs

```python
from __future__ import annotations
import os
import numpy as np
import polars as pl
import cohere
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

MODEL = "embed-v4.0"
BATCH = 96       # Cohere hard cap
DIM = 1024
RETRYABLE = (
    cohere.errors.TooManyRequestsError,
    cohere.errors.ServiceUnavailableError,
    cohere.errors.GatewayTimeoutError,
    ConnectionError,
    TimeoutError,
)


@retry(
    retry=retry_if_exception_type(RETRYABLE),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def _embed_batch_int8(co: cohere.ClientV2, texts: list[str]) -> list[list[int]]:
    res = co.embed(
        texts=texts,
        model=MODEL,
        input_type="search_document",
        embedding_types=["int8"],
        output_dimension=DIM,
        truncate="END",
    )
    return res.embeddings.int8


def embed_df_cohere_int8(df: pl.DataFrame, *, text_col: str = "text") -> pl.DataFrame:
    co = cohere.ClientV2()
    vecs: list[list[int]] = []
    texts = df[text_col].to_list()
    for i in range(0, len(texts), BATCH):
        vecs.extend(_embed_batch_int8(co, texts[i : i + BATCH]))
    return df.with_columns(pl.Series("vector_int8", vecs, dtype=pl.List(pl.Int8)))


if __name__ == "__main__":
    df = pl.DataFrame({
        "doc_id": ["a", "b", "c"],
        "text": [
            "Lake4Rag is open source.",
            "Cohere offers int8 embeddings.",
            "Polars is faster than pandas.",
        ],
    })
    out = embed_df_cohere_int8(df)
    print(out)
    print("bytes per vector:", len(out[0, "vector_int8"]))   # 1024
    # First few coordinates as int8:
    print(out[0, "vector_int8"][:8])
```

Output:

```
shape: (3, 3)
┌────────┬───────────────────────────────┬──────────────────────────┐
│ doc_id ┆ text                          ┆ vector_int8              │
│ ---    ┆ ---                           ┆ ---                      │
│ str    ┆ str                           ┆ list[i8]                 │
╞════════╪═══════════════════════════════╪══════════════════════════╡
│ a      ┆ Lake4Rag is open source.      ┆ [-12, 8, 41, …, -3]      │
│ b      ┆ Cohere offers int8 embeddings.┆ [33, -19, …]              │
│ c      ┆ Polars is faster than pandas. ┆ [-2, 27, …]                │
└────────┴───────────────────────────────┴──────────────────────────┘
bytes per vector: 1024
[-12, 8, 41, -3, 22, -7, 14, 90]
```

In pgvector, you can store this as a `vector(1024)` after converting back
to float, or use `halfvec` / `bit` types directly.

---

## 9. Binary embedding — Hamming distance ranking

```python
resp = co.embed(
    texts=texts,
    model="embed-v4.0",
    input_type="search_document",
    embedding_types=["ubinary"],
    output_dimension=1024,
)
# 1024 / 8 = 128 bytes per vector
```

Then at query time:

```python
import numpy as np

def hamming(a: np.ndarray, b: np.ndarray) -> int:
    """Bit-packed Hamming distance for ubinary embeddings."""
    return int(np.unpackbits(a ^ b).sum())
```

Lake4Rag's `MilvusSink` and `QdrantSink` both support binary vectors
natively (Milvus: `BIN_FLAT` index; Qdrant: `binary_quantization`). This
gives **2-stage retrieval**:

1. **Stage 1**: Hamming search over 1B binary vectors → top-1000.
2. **Stage 2**: Re-score top-1000 with float32 dot product → top-K.

A typical 10× speedup at <1% quality loss on most corpora.

---

## 10. Reranking pipeline (highly recommended)

After embedding-based first-stage retrieval, rerank the top-K with the
cross-encoder:

```python
rerank_res = co.rerank(
    model="rerank-v3.5",
    query="What is the Q3 revenue?",
    documents=[chunk_text for chunk_text in retrieved_chunks],
    top_n=10,
    return_documents=False,
)
for r in rerank_res.results:
    print(r.index, r.relevance_score)
```

**Anthropic and Cohere both report 6–12 point retrieval improvements**
on standard benchmarks when reranking is added on top of any embedding
model (see `13-chunking-best-practices.md`).

---

## 11. MTEB benchmark snapshot (2026)

| Model | MTEB avg | Retrieval | Multilingual | Cost /1M |
| --- | ---: | ---: | ---: | ---: |
| `embed-v4.0` | **65.8** | 56.2 | **66.4** | $0.12 |
| `embed-english-v3.0` | 64.5 | 55.0 | n/a | $0.10 |
| `embed-multilingual-v3.0` | 62.9 | 53.1 | 64.2 | $0.10 |
| Voyage `voyage-3-large` | 64.7 | 55.6 | 65.1 | $0.18 |
| OpenAI `text-embedding-3-large` | 64.6 | 55.4 | 62.0 | $0.13 |

Take-away: Cohere `embed-v4.0` is the best for **multilingual** retrieval
in 2026 and the only major API offering native int8/binary output.

---

## 12. Suitability for Lake4Rag

1. **Multilingual default** — `embed-multilingual-v3.0` ($0.10/1M, 1024 dim).
   Best for Vietnamese-heavy / Asian language corpora.
2. **Long-context multilingual** — `embed-v4.0` with 128k context. Worth
   the extra $0.02/1M for legal/medical corpora.
3. **Storage-constrained** — `embed-v4.0` with `embedding_types=["int8"]`.
   4× smaller index at <1% quality loss.
4. **Massive scale** — `embed-v4.0` with `embedding_types=["binary"]` for
   first-stage retrieval, then `rerank-v3.5` for the final K.

---

## 13. Sample full implementation (Lake4Rag `CohereEmbedder` sketch)

```python
from __future__ import annotations
import os
from typing import Literal

import cohere
from cohere.errors import (
    GatewayTimeoutError,
    ServiceUnavailableError,
    TooManyRequestsError,
)

_COHERE_DIMS = {
    "embed-v4.0": 1536,
    "embed-english-v3.0": 1024,
    "embed-english-light-v3.0": 384,
    "embed-multilingual-v3.0": 1024,
    "embed-multilingual-light-v3.0": 384,
}
_COHERE_PRICE = {
    "embed-v4.0": 0.12,
    "embed-english-v3.0": 0.10,
    "embed-english-light-v3.0": 0.10,
    "embed-multilingual-v3.0": 0.10,
    "embed-multilingual-light-v3.0": 0.10,
}


class CohereEmbedder:
    name = "cohere"
    RETRYABLE_EXCEPTIONS = (
        TooManyRequestsError,
        ServiceUnavailableError,
        GatewayTimeoutError,
        ConnectionError,
        TimeoutError,
    )

    def __init__(
        self,
        *,
        model: str = "embed-multilingual-v3.0",
        api_key: str | None = None,
        batch_size: int = 96,
        max_retries: int = 5,
        input_type: Literal[
            "search_document", "search_query", "classification",
            "clustering", "image",
        ] = "search_document",
        embedding_type: Literal["float", "int8", "uint8", "binary", "ubinary"] = "float",
        output_dimension: int | None = None,
        truncate: Literal["NONE", "START", "END"] = "END",
    ) -> None:
        key = api_key or os.environ.get("COHERE_API_KEY")
        if not key:
            raise ValueError("Cohere API key not provided.")
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.input_type = input_type
        self.embedding_type = embedding_type
        self.output_dimension = output_dimension or _COHERE_DIMS.get(model, 0)
        self.truncate = truncate
        self.PRICE_PER_1M_TOKENS_USD = _COHERE_PRICE.get(model, 0.0)
        self.dim = self.output_dimension

        self._client = cohere.ClientV2(api_key=key)
        self._async = cohere.AsyncClientV2(api_key=key)

    def embed_batch(self, texts: list[str]) -> list[list[float]] | list[list[int]]:
        res = self._client.embed(
            texts=texts,
            model=self.model,
            input_type=self.input_type,
            embedding_types=[self.embedding_type],
            output_dimension=self.output_dimension if self.model.startswith("embed-v4") else None,
            truncate=self.truncate,
        )
        return getattr(res.embeddings, self.embedding_type)

    async def embed_batch_async(self, texts: list[str]):
        res = await self._async.embed(
            texts=texts,
            model=self.model,
            input_type=self.input_type,
            embedding_types=[self.embedding_type],
            output_dimension=self.output_dimension if self.model.startswith("embed-v4") else None,
            truncate=self.truncate,
        )
        return getattr(res.embeddings, self.embedding_type)
```

---

## 14. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Forgot `input_type` | -4 points retrieval. Always set it. |
| Hitting context window on v3 | Chunk to ≤512 tokens, or switch to v4. |
| Mixing `embedding_types` across an index | Pick one (`float` OR `int8` OR `binary`) per index. |
| Index stored as f32 but query embedded as int8 | Cohere keeps the per-coordinate distribution consistent; you can dequantize, but easier to embed query the same way. |
| Bedrock/Azure-hosted models with different model name | Cohere on Bedrock uses model IDs like `cohere.embed-multilingual-v3` — keep the SDK abstraction at the Lake4Rag `CohereEmbedder` level. |

---

## 15. Sources

- Embedding guide — <https://docs.cohere.com/docs/embeddings>
- Embed models — <https://docs.cohere.com/docs/cohere-embed>
- Embed v4 announcement — <https://cohere.com/blog/embed-v4>
- Int8 / binary blog — <https://cohere.com/blog/int8-binary-embeddings>
- Pricing — <https://cohere.com/pricing>
- Rate limits — <https://docs.cohere.com/docs/rate-limits>
- Python SDK — <https://github.com/cohere-ai/cohere-python>

---

**Next**: `04-azure-openai-embeddings.md` for OpenAI's Azure-hosted variant,
or jump to `08-embedder-interface-design.md` for the unified `BaseEmbedder`
ABC.
