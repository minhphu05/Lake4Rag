# 05 — sentence-transformers (Local Models)

> **TL;DR for Lake4Rag**: `sentence-transformers` (UKPLab) is the de-facto
> framework for running embedding models **locally, in-process, without an
> API call**. Lake4Rag's `LocalEmbedder` uses it to load any HuggingFace
> embedding checkpoint — including `BAAI/bge-m3` for multilingual
> (Vietnamese ✅), `BAAI/bge-large-en-v1.5` for English, and
> `intfloat/multilingual-e5-large` for cross-lingual retrieval. Local
> embedding is free (no $/token), private (data never leaves your box), and
> fast on GPU (10k tokens/sec on a single A100), but you own the inference
> infrastructure.

**Official repo**: <https://github.com/UKPLab/sentence-transformers>
**Docs**: <https://sbert.net/>
**Models hub**: <https://huggingface.co/models?library=sentence-transformers>

---

## 1. Why local embedding for Lake4Rag

| Reason | Detail |
| --- | --- |
| **Cost** | $0 per token after model download. A workstation GPU pays for itself in 100M tokens vs. paid APIs. |
| **Privacy** | Sensitive data (legal, medical, finance) never crosses an org boundary. |
| **Latency** | No HTTPS round-trip — sub-millisecond per chunk on GPU. |
| **Offline / air-gap** | Works in network-isolated environments. |
| **Vendor lock-in** | Lake4Rag's index stays portable; switch models without API contract changes. |
| **Custom finetuning** | Train your own model on your domain (PyTorch + sentence-transformers built-in trainers). |

Trade-offs:

| Cost | Detail |
| --- | --- |
| **You own ops** | GPU provisioning, model warmup, OOM handling. |
| **Slower than batch APIs** for huge corpora (you can only push as many tokens/sec as your single GPU). |
| **Quality gap** vs. SOTA paid APIs is 2–5 MTEB points on most benchmarks. |
| **Disk size** | Best multilingual model (`bge-m3`) is 2.3 GB on disk. |

---

## 2. Model line-up (Lake4Rag-relevant picks, 2026)

### 2.1 English-only

| Model | Dim | Context | Size | MTEB Retrieval | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 | 23 MB | 41.0 | The classic; tiny + fast |
| `sentence-transformers/all-mpnet-base-v2` | 768 | 384 | 109 MB | 49.3 | Strong baseline |
| `BAAI/bge-large-en-v1.5` | 1024 | 512 | 1.34 GB | 54.3 | Best for English alone |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 1024 | 8192 | 1.36 GB | 55.4 | **Long context + SOTA** |
| `Alibaba-NLP/gte-large-en-v1.5` | 1024 | 8192 | 1.34 GB | 54.0 | Long context, strong |
| `Qwen/Qwen3-Embedding-0.6B` | 1024 | 32k | 1.2 GB | 56.0 | Newest (2025-Q4) |

### 2.2 Multilingual (including Vietnamese)

| Model | Dim | Context | Size | Languages | MTEB Retrieval |
| --- | ---: | ---: | ---: | --- | ---: |
| `BAAI/bge-m3` | 1024 | **8192** | 2.27 GB | **100+** (Vi ✅, Zh ✅, Ja ✅, Ko ✅, Ar ✅) | 52.0 |
| `intfloat/multilingual-e5-large` | 1024 | 512 | 2.24 GB | 100+ | 51.4 |
| `intfloat/multilingual-e5-large-instruct` | 1024 | 512 | 2.24 GB | 100+ | 53.0 |
| `Alibaba-NLP/gte-multilingual-base` | 768 | 8192 | 305 MB | 100+ | 50.2 |

### 2.3 Vietnamese-specific

| Model | Dim | Context | Size | Notes |
| --- | ---: | ---: | ---: | --- |
| `keepitreal/vietnamese-sbert` | 768 | 256 | 110 MB | Vietnamese fine-tune of mpnet |
| `bkai-foundation-models/vietnamese-bi-encoder` | 768 | 256 | 135 MB | BKAI's Vietnamese model |

> **Lake4Rag default for Vietnamese**: `BAAI/bge-m3`. It's the best
> all-rounder and supports 8k context. Use Vietnamese-specific models only
> when domain-tuning matters more than general quality.

### 2.4 Code

| Model | Dim | Context | Size | MTEB Code |
| --- | ---: | ---: | ---: | ---: |
| `jinaai/jina-embeddings-v2-base-code` | 768 | 8192 | 322 MB | 65.0 |
| `microsoft/codebert-base` | 768 | 512 | 480 MB | 53.0 |

---

## 3. Install

```bash
pip install -U 'sentence-transformers>=3.4.0' torch
# Optional: faster inference with FlashAttention 2 (Linux+CUDA only)
pip install flash-attn --no-build-isolation
# For ONNX export / inference
pip install optimum[onnxruntime-gpu]
```

For Lake4Rag:

```bash
pip install 'lake4rag[local]'   # pulls sentence-transformers + torch
```

---

## 4. Hello world

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-m3")

embeddings = model.encode(
    [
        "Polars là một thư viện DataFrame được viết bằng Rust.",   # Vietnamese
        "Lake4Rag is a stateful RAG data pipeline framework.",      # English
    ],
    batch_size=32,
    show_progress_bar=False,
    normalize_embeddings=True,   # L2-normalize so dot product == cosine similarity
    convert_to_numpy=True,
)

print(embeddings.shape)          # (2, 1024)
print(embeddings.dtype)           # float32
```

The first call **downloads** the model into `~/.cache/huggingface/hub/`.
After that it's local.

---

## 5. Device selection (CPU vs CUDA vs MPS)

```python
import torch
from sentence_transformers import SentenceTransformer

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model = SentenceTransformer("BAAI/bge-m3", device=device)

# Multi-GPU?
pool = model.start_multi_process_pool()                 # spawns one worker per GPU
embeddings = model.encode_multi_process(texts, pool, batch_size=64)
model.stop_multi_process_pool(pool)
```

### 5.1 Performance numbers (rough)

Single-GPU benchmark, `BAAI/bge-m3`, batch_size=32, max_length=512:

| Hardware | Tokens/sec | Vectors/sec |
| --- | ---: | ---: |
| Intel i7 13700K (CPU, fp32) | 1,200 | 8 |
| Apple M3 Max (MPS) | 4,500 | 35 |
| NVIDIA RTX 4090 (fp16) | 28,000 | 220 |
| NVIDIA A100 80GB (fp16) | 65,000 | 510 |
| NVIDIA H100 (fp16) | 110,000 | 850 |

A single A100 can embed **all of English Wikipedia in 4 hours**.

---

## 6. Half-precision / quantization

```python
# fp16 — 2x speedup with negligible quality loss on most models
model = SentenceTransformer("BAAI/bge-m3", model_kwargs={"torch_dtype": torch.float16})

# bf16 — same speed as fp16, larger dynamic range; for A100/H100/MI300
model = SentenceTransformer("BAAI/bge-m3", model_kwargs={"torch_dtype": torch.bfloat16})

# int8 dynamic quantization (CPU only, sometimes worth it)
import torch.quantization
model._first_module().auto_model = torch.quantization.quantize_dynamic(
    model._first_module().auto_model, {torch.nn.Linear}, dtype=torch.qint8
)
```

---

## 7. The right prompt — many models need a prefix!

Some popular models require **task-specific prefixes** appended at encode-time
to hit their published MTEB scores. Lake4Rag wraps these inside `LocalEmbedder`:

| Model | Document prefix | Query prefix |
| --- | --- | --- |
| `intfloat/e5-large-v2` | `"passage: "` | `"query: "` |
| `intfloat/multilingual-e5-large` | `"passage: "` | `"query: "` |
| `BAAI/bge-large-en-v1.5` | (none) | `"Represent this sentence for searching relevant passages: "` |
| `Snowflake/arctic-embed-l-v2.0` | (none) | `"query: "` |
| `BAAI/bge-m3` | (none) | (none) — does not need prefixes |

Wrong prefix = ~5 MTEB point drop. Always check the model's README.

```python
def encode_documents(model, texts: list[str]) -> list[list[float]]:
    return model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True).tolist()

def encode_queries(model, texts: list[str]) -> list[list[float]]:
    return model.encode([f"query: {t}" for t in texts], normalize_embeddings=True).tolist()
```

---

## 8. Matryoshka truncation (for newer models)

Newer models (`bge-m3`, `Snowflake/arctic-embed-l-v2.0`, `Qwen3-Embedding`)
were trained with Matryoshka Representation Learning — truncate without
re-training:

```python
vecs = model.encode(texts, normalize_embeddings=True)  # (N, 1024)
vecs_512 = vecs[:, :512]                                 # truncate
vecs_512 = vecs_512 / np.linalg.norm(vecs_512, axis=1, keepdims=True)  # re-normalize
```

Quality loss is typically ≤1 MTEB point at 512 dim, ~3 points at 256 dim.

---

## 9. End-to-end Lake4Rag `LocalEmbedder`

```python
from __future__ import annotations
import os
from typing import Iterable
import numpy as np
import polars as pl
import torch

# Tiny shim so the module imports without sentence-transformers installed.
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment]


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LocalEmbedder:
    name = "local"
    PRICE_PER_1M_TOKENS_USD = 0.0   # it's local, free
    RETRYABLE_EXCEPTIONS: tuple = ()  # local; transient OOM is non-retryable

    # Optional per-model prefix tables. Extend as you onboard new models.
    _DOC_PREFIX = {
        "intfloat/multilingual-e5-large": "passage: ",
        "intfloat/multilingual-e5-large-instruct": "passage: ",
        "intfloat/e5-large-v2": "passage: ",
    }
    _QUERY_PREFIX = {
        "intfloat/multilingual-e5-large": "query: ",
        "intfloat/multilingual-e5-large-instruct": "query: ",
        "intfloat/e5-large-v2": "query: ",
        "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
        "Snowflake/snowflake-arctic-embed-l-v2.0": "query: ",
    }

    def __init__(
        self,
        *,
        model: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
        truncate_dim: int | None = None,
        torch_dtype: str | None = "float16",  # "float16", "bfloat16", "float32", or None
    ) -> None:
        if SentenceTransformer is None:
            raise ImportError(
                "LocalEmbedder requires the 'local' extra. "
                "Install with: pip install 'lake4rag[local]'"
            )
        model_kwargs = {}
        if torch_dtype:
            model_kwargs["torch_dtype"] = getattr(torch, torch_dtype)

        self.model_name = model
        self.batch_size = batch_size
        self.normalize = normalize
        self.truncate_dim = truncate_dim
        self.device = device or _pick_device()
        self._model = SentenceTransformer(model, device=self.device, model_kwargs=model_kwargs)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        if self.truncate_dim is not None:
            self.dim = self.truncate_dim

    def _wrap_docs(self, texts: list[str]) -> list[str]:
        prefix = self._DOC_PREFIX.get(self.model_name, "")
        return [prefix + t for t in texts] if prefix else texts

    def _wrap_queries(self, texts: list[str]) -> list[str]:
        prefix = self._QUERY_PREFIX.get(self.model_name, "")
        return [prefix + t for t in texts] if prefix else texts

    def _post(self, vecs: np.ndarray) -> list[list[float]]:
        if self.truncate_dim is not None:
            vecs = vecs[:, : self.truncate_dim]
            if self.normalize:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
                vecs = vecs / norms
        return vecs.astype(np.float32).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        prefixed = self._wrap_docs(texts)
        vecs = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return self._post(vecs)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        prefixed = self._wrap_queries(texts)
        vecs = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return self._post(vecs)

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        # Run blocking inference in a thread to keep the event loop responsive.
        import asyncio
        return await asyncio.to_thread(self.embed_batch, texts)
```

---

## 10. Multi-GPU encode (large backfills)

```python
def embed_df_multi_gpu(df: pl.DataFrame, *, model_name: str = "BAAI/bge-m3") -> pl.DataFrame:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    pool = model.start_multi_process_pool()   # one worker per CUDA device
    try:
        vecs = model.encode_multi_process(
            df["text"].to_list(),
            pool,
            batch_size=64,
            normalize_embeddings=True,
        )
    finally:
        model.stop_multi_process_pool(pool)
    return df.with_columns(pl.Series("vector", vecs.tolist()))
```

On a 4-GPU box (4×A100), this scales nearly linearly: ~250M tokens/hour
end-to-end.

---

## 11. Selecting a model — decision tree

```
Are you English-only?
├── Yes ──► Are you token-budget-tight on dim?
│           ├── Yes ──► all-MiniLM-L6-v2 (384 dim)
│           └── No ──► BAAI/bge-large-en-v1.5 (1024 dim)
│
└── No ──► Are you Vietnamese-heavy / Asian languages?
            ├── Yes ──► BAAI/bge-m3 (1024 dim, 8k context) ✅ Lake4Rag default
            └── No ──► intfloat/multilingual-e5-large
```

Long documents (≥1k tokens chunks):
- **English**: `Snowflake/snowflake-arctic-embed-l-v2.0` (8k context).
- **Multilingual**: `BAAI/bge-m3` (8k context).

Code:
- `jinaai/jina-embeddings-v2-base-code` (768 dim, 8k context).

---

## 12. ONNX / OpenVINO export (production deployment)

For CPU-only production servers, export to ONNX:

```bash
optimum-cli export onnx \
  --model BAAI/bge-m3 \
  --task feature-extraction \
  --device cpu \
  ./bge-m3-onnx/
```

Inference (≈2× faster than PyTorch on CPU):

```python
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("./bge-m3-onnx")
model = ORTModelForFeatureExtraction.from_pretrained("./bge-m3-onnx", provider="CPUExecutionProvider")

batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="np")
out = model(**batch)
# Take [CLS] pooled output (or apply mean pooling like sentence-transformers does)
embeddings = out.last_hidden_state[:, 0, :]
```

For higher throughput at scale, use **TEI** (HuggingFace Text Embeddings
Inference) — see `07-huggingface-tei.md`.

---

## 13. MTEB benchmarks (Jan 2026)

| Model | Open? | Dim | Context | MTEB Retrieval | Cost |
| --- | --- | ---: | ---: | ---: | --- |
| **Local: BAAI/bge-m3** | ✅ | 1024 | 8192 | 52.0 | Free |
| **Local: bge-large-en-v1.5** | ✅ | 1024 | 512 | 54.3 | Free |
| **Local: Qwen3-Embedding-0.6B** | ✅ | 1024 | 32k | 56.0 | Free |
| **Local: Snowflake/arctic-embed-l-v2.0** | ✅ | 1024 | 8192 | 55.4 | Free |
| Voyage `voyage-3-large` | ❌ | 1024 | 32k | 55.6 | $0.18/M |
| OpenAI `text-embedding-3-large` | ❌ | 1024 | 8191 | 55.0 | $0.13/M |
| Cohere `embed-v4.0` | ❌ | 1024 | 128k | 56.2 | $0.12/M |

Local models are now **within 2 points of the SOTA paid APIs** for many
benchmarks — a closed gap from 2023 when local-vs-API was 8+ points apart.

---

## 14. Suitability for Lake4Rag

1. **Default local model**: `BAAI/bge-m3` (Vietnamese-friendly, 8k context).
2. **English-only premium local**: `Snowflake/snowflake-arctic-embed-l-v2.0`.
3. **Tiny/cheap local**: `sentence-transformers/all-MiniLM-L6-v2`.
4. **GPU strongly recommended** for any pipeline >1k chunks.
5. **Avoid mixing local + paid embeddings in the same index** — different
   models live in incompatible vector spaces.

---

## 15. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Forgot `normalize_embeddings=True` | Cosine similarity is wrong without normalization. |
| Forgot prefix (e5, bge query) | -5 MTEB points. Check model README. |
| Loading on CPU when GPU available | Explicitly pass `device="cuda"` or rely on `_pick_device()`. |
| OOM on long texts | `max_seq_length=512` (or model's max) — sentence-transformers does NOT truncate by default. |
| Mixing prefix-dependent and prefix-free models | Pin one model per index. |
| Slow first-load | Pre-download model in CI; mount HF cache as a volume in Docker. |

---

## 16. Sources

- sentence-transformers — <https://www.sbert.net/>
- BAAI/bge-m3 model card — <https://huggingface.co/BAAI/bge-m3>
- Snowflake/arctic-embed-l-v2.0 — <https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0>
- Qwen3-Embedding — <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>
- MTEB leaderboard — <https://huggingface.co/spaces/mteb/leaderboard>
- Vietnamese SBERT — <https://huggingface.co/keepitreal/vietnamese-sbert>
- intfloat/multilingual-e5-large — <https://huggingface.co/intfloat/multilingual-e5-large>

---

**Next**: `06-jina-embeddings.md` for the long-context Jina API, or
`07-huggingface-tei.md` for the production self-hosted server.
