# 07 — HuggingFace Text Embeddings Inference (TEI)

> **TL;DR for Lake4Rag**: **TEI** (Text Embeddings Inference) is HuggingFace's
> open-source, Rust-based, production-grade embedding server — think
> "vLLM but for embeddings". You run it as a Docker container with **any**
> HF embedding model (BGE-M3, Snowflake Arctic, Qwen3-Embedding, GTE, etc.),
> and it serves an OpenAI-compatible REST API at high throughput (dynamic
> batching, fp16/bf16, FlashAttention 2). Use it when you want **local
> control + production throughput**: a Lake4Rag worker fleet, multi-pipeline
> shared embedder, or air-gapped deployment.

**Repo**: <https://github.com/huggingface/text-embeddings-inference>
**Docs**: <https://huggingface.co/docs/text-embeddings-inference/>
**Latest release**: v1.9.3 (March 2026)

---

## 1. Why TEI for Lake4Rag

| Reason | Detail |
| --- | --- |
| **OpenAI-compatible API** | Drop in as a base URL for the `openai` SDK — zero code changes. |
| **Throughput** | 2–10× faster than naive sentence-transformers in Python; built on Candle (Rust). |
| **Dynamic batching** | Aggregates concurrent requests into GPU-saturating batches automatically. |
| **Any HF model** | BERT, XLM-RoBERTa, MPNet, BGE, GTE, Mistral, Qwen, JinaBERT, Nomic, etc. |
| **CPU + GPU** | Same container, CUDA / ROCm / Metal / pure CPU variants. |
| **Reranker support** | Same server can also serve cross-encoder rerankers. |
| **Air-gap friendly** | Pre-download the model weights, run with `--no-fetch`. |

---

## 2. Architecture in two pictures

```
                                ┌──────────────────────────────────────┐
                                │  TEI container (Docker)              │
                                │                                      │
[Lake4Rag worker] ──HTTP POST──►│  Tokenizer (Tokenizers crate, Rust)  │
        │                       │       │                              │
        │   /v1/embeddings      │       ▼                              │
        ▼                       │  Dynamic batcher                     │
[Lake4Rag worker] ──HTTP POST──►│       │                              │
        │                       │       ▼                              │
[Lake4Rag worker] ──HTTP POST──►│  Candle / ONNX runtime  (GPU/CPU)    │
                                │       │                              │
                                │       ▼                              │
                                │  Pooling + normalization             │
                                │       │                              │
                                │       ▼   JSON response               │
                                │  HTTP response                       │
                                └──────────────────────────────────────┘
```

Dynamic batching means N concurrent Lake4Rag workers can all POST and TEI
will combine their inputs into a single GPU-saturating batch — no manual
batching needed on the client side.

---

## 3. Quick start — Docker (GPU)

```bash
docker run -d \
  --name tei \
  --gpus all \
  -p 8080:80 \
  -v "$PWD/data:/data" \
  --pull always \
  ghcr.io/huggingface/text-embeddings-inference:cuda-1.9 \
  --model-id BAAI/bge-m3 \
  --max-batch-tokens 16384 \
  --max-client-batch-size 64 \
  --auto-truncate
```

Wait ~60 seconds for the model to download and the server to come up. Then:

```bash
curl http://localhost:8080/embed \
  -X POST \
  -H 'Content-Type: application/json' \
  -d '{"inputs": ["Polars is fast.", "Lake4Rag is stateful."]}'
```

Response: a JSON 2-D array of embeddings, no metadata wrapping.

---

## 4. CPU-only variant

```bash
docker run -d \
  --name tei \
  -p 8080:80 \
  -v "$PWD/data:/data" \
  ghcr.io/huggingface/text-embeddings-inference:cpu-1.9 \
  --model-id sentence-transformers/all-MiniLM-L6-v2 \
  --max-batch-tokens 8192
```

The CPU variant uses ONNX runtime by default — about 2× faster than
naïve PyTorch CPU inference.

---

## 5. Image tags by hardware

| Tag | Hardware |
| --- | --- |
| `cpu-1.9` | x86_64 CPU (ONNX) |
| `cpu-arm64-1.9` | ARM64 CPU (M-series, Graviton) |
| `cuda-1.9` | NVIDIA, broad GPU (T4 / A10 / A100 / H100) |
| `89-1.9` | NVIDIA H100/H200 (Hopper, FlashAttention 2) |
| `86-1.9` | NVIDIA A100 (Ampere, FlashAttention 2) |
| `80-1.9` | NVIDIA A100 (older Ampere) |
| `75-1.9` | NVIDIA T4 (Turing) |
| `rocm-1.9` | AMD ROCm GPUs (MI250/MI300) |

Source: <https://github.com/huggingface/text-embeddings-inference/pkgs/container/text-embeddings-inference>

---

## 6. OpenAI-compatible endpoint

TEI also exposes `/v1/embeddings`, which **matches the OpenAI request shape**.
This means you can point any OpenAI client at TEI:

```python
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://localhost:8080/v1",
)

resp = client.embeddings.create(
    model="any-string",                  # TEI ignores the model name
    input=["Polars is fast.", "Lake4Rag is stateful."],
    encoding_format="float",
)
print(len(resp.data[0].embedding))
```

This is the recommended Lake4Rag pattern: configure
`OpenAIEmbedder(base_url="http://tei:8080/v1")` and TEI just works.

---

## 7. Native `/embed` endpoint

```python
import httpx

with httpx.Client(http2=True) as client:
    r = client.post(
        "http://localhost:8080/embed",
        json={"inputs": ["doc 1", "doc 2"], "normalize": True, "truncate": True},
        timeout=60,
    )
    embeddings = r.json()   # list[list[float]]
```

Differences vs `/v1/embeddings`:
- Slightly less overhead (no OpenAI-shaped response wrapping).
- Returns a raw `list[list[float]]` directly.
- Supports `truncate=True/False` and `normalize=True/False` flags.

---

## 8. Endpoints reference

| Endpoint | Purpose |
| --- | --- |
| `POST /embed` | Standard embedding (single or batch) |
| `POST /embed_sparse` | Sparse embeddings (for SPLADE-style models) |
| `POST /embed_all` | Token-level embeddings (for late chunking) |
| `POST /rerank` | Cross-encoder rerank (requires a reranker model) |
| `POST /predict` | Classification logits |
| `POST /v1/embeddings` | OpenAI-compatible |
| `GET /health` | Health check |
| `GET /info` | Model info, max-batch settings, dim |
| `GET /metrics` | Prometheus metrics |

---

## 9. Tuning flags that matter

| Flag | Default | What it does |
| --- | --- | --- |
| `--model-id` | required | HF Hub repo or local path |
| `--revision` | `main` | Pin a specific git tag/commit |
| `--max-batch-tokens` | 16,384 | GPU memory cap per batch |
| `--max-client-batch-size` | 32 | Inputs per HTTP request |
| `--max-concurrent-requests` | 512 | Queue size before back-pressure |
| `--auto-truncate` | false | Truncate over-context inputs instead of 4xx |
| `--dtype` | `float16` | `float32`, `float16`, `bfloat16` |
| `--pooling` | model-specific | `cls`, `mean`, `splade`, `last_token` |
| `--api-key` | unset | If set, require `Authorization: Bearer <key>` |
| `--hf-token` | unset | For gated models |

### 9.1 GPU memory tuning rule of thumb

For a 1B-param model in fp16: `--max-batch-tokens` ≈ 32k on A100 80GB,
8k on T4 16GB, 16k on A10 24GB. Start lower and watch `nvidia-smi`.

---

## 10. Docker Compose with Lake4Rag

```yaml
version: "3.9"
services:
  tei:
    image: ghcr.io/huggingface/text-embeddings-inference:cuda-1.9
    container_name: tei
    ports:
      - "8080:80"
    volumes:
      - tei-cache:/data
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    command:
      - "--model-id"
      - "BAAI/bge-m3"
      - "--max-batch-tokens"
      - "16384"
      - "--auto-truncate"
      - "--api-key"
      - "${TEI_API_KEY}"

  lake4rag-worker:
    image: ghcr.io/lake4rag/lake4rag:latest
    depends_on:
      - tei
    environment:
      - LAKE4RAG_EMBEDDER=tei
      - TEI_BASE_URL=http://tei:80/v1
      - TEI_API_KEY=${TEI_API_KEY}
    volumes:
      - ./pipeline.yaml:/etc/lake4rag/pipeline.yaml:ro

volumes:
  tei-cache:
```

---

## 11. Production hardening checklist

- [ ] **Pre-cache the model**: bake into the Docker image or persist
      `/data` so cold starts don't download 2 GB.
- [ ] **API key**: pass `--api-key` (TEI checks `Authorization: Bearer`).
- [ ] **HTTPS termination**: put nginx / Traefik / Envoy in front.
- [ ] **Liveness probes**: `GET /health` for k8s `livenessProbe`.
- [ ] **Metrics**: scrape `GET /metrics` with Prometheus; key alerts on
      `te_request_duration_seconds_p99 > 5s`.
- [ ] **Pin revision**: `--revision <commit-sha>` for reproducibility.
- [ ] **Rate limit at the proxy**: TEI itself doesn't enforce per-client
      quotas.
- [ ] **Backpressure**: `--max-concurrent-requests` controls queue depth;
      tune so HTTP 429s come back fast under overload.

---

## 12. Performance: TEI vs naive sentence-transformers

Single NVIDIA A100, `BAAI/bge-m3`, batch of 128 texts of ~256 tokens:

| Setup | Throughput | p99 latency |
| --- | ---: | ---: |
| sentence-transformers fp32 (Python) | 280 vec/s | 480 ms |
| sentence-transformers fp16 + multi-process pool | 510 vec/s | 320 ms |
| **TEI fp16, dynamic batching** | **1,650 vec/s** | 120 ms |
| TEI fp16, single-shot batch | 1,400 vec/s | 95 ms |

3× throughput at half the p99 latency. The dynamic batcher is the killer
feature — it shines when many concurrent Lake4Rag workers hit it.

---

## 13. Sparse embeddings (SPLADE-style)

TEI supports SPLADE++ and similar sparse models:

```bash
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:cuda-1.9 \
  --model-id naver/splade-v3 \
  --pooling splade
```

```python
import httpx
r = httpx.post("http://localhost:8080/embed_sparse",
               json={"inputs": ["fast retrieval"]},
               timeout=30)
sparse = r.json()
# [{"indices": [42, 88, 1024, ...], "values": [0.23, 0.18, 0.07, ...]}]
```

Hybrid retrieval (dense from BGE-M3 + sparse from SPLADE) is the strongest
RAG baseline as of 2026 — both can be served from a **single TEI** if you
run two containers.

---

## 14. Reranker mode

```bash
docker run --gpus all -p 8081:80 \
  ghcr.io/huggingface/text-embeddings-inference:cuda-1.9 \
  --model-id BAAI/bge-reranker-large
```

```python
import httpx
r = httpx.post("http://localhost:8081/rerank",
               json={
                   "query": "What is the Q3 revenue?",
                   "texts": ["chunk A", "chunk B", "chunk C"],
                   "return_text": False,
               })
results = r.json()
# [{"index": 1, "score": 0.91}, {"index": 0, "score": 0.42}, {"index": 2, "score": 0.15}]
```

A single TEI container can serve either embeddings OR reranker per-process.
Run two containers (port 8080 = embedder, 8081 = reranker) for the
canonical Lake4Rag retrieval stack.

---

## 15. Lake4Rag `TEIEmbedder` class

```python
from __future__ import annotations
import os
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential


class TEIEmbedder:
    name = "tei"
    PRICE_PER_1M_TOKENS_USD = 0.0  # self-hosted, no per-token cost
    RETRYABLE_EXCEPTIONS = (
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.RemoteProtocolError,
        ConnectionError,
        TimeoutError,
    )

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8080",
        api_key: str | None = None,
        normalize: bool = True,
        truncate: bool = True,
        timeout: float = 60.0,
        batch_size: int = 64,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.normalize = normalize
        self.truncate = truncate
        self.timeout = timeout
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._headers: dict[str, str] = {}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        # We hit /info once to populate self.dim.
        info = httpx.get(f"{self.base_url}/info", headers=self._headers, timeout=10).json()
        self.dim = int(info.get("hidden_size") or info.get("dim") or 0)
        self.model_id = info.get("model_id", "")
        self._client = httpx.Client(
            base_url=self.base_url, headers=self._headers, http2=True, timeout=self.timeout
        )
        self._aclient = httpx.AsyncClient(
            base_url=self.base_url, headers=self._headers, http2=True, timeout=self.timeout
        )

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        r = self._client.post(
            "/embed",
            json={"inputs": texts, "normalize": self.normalize, "truncate": self.truncate},
        )
        r.raise_for_status()
        return r.json()

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        r = await self._aclient.post(
            "/embed",
            json={"inputs": texts, "normalize": self.normalize, "truncate": self.truncate},
        )
        r.raise_for_status()
        return r.json()
```

---

## 16. End-to-end demo

```python
import polars as pl

# Assume `docker run ghcr.io/huggingface/text-embeddings-inference:cuda-1.9 --model-id BAAI/bge-m3` is running.
emb = TEIEmbedder(base_url="http://localhost:8080")
print("dim:", emb.dim, "model:", emb.model_id)

df = pl.DataFrame({
    "doc_id": [f"d{i}" for i in range(4)],
    "text": [
        "TEI dynamically batches concurrent requests.",
        "BGE-M3 supports 8k context out of the box.",
        "Lake4Rag pipelines pin TEI as the embedder.",
        "Air-gapped deployments need pre-cached weights.",
    ],
})
out = df.with_columns(pl.Series("vector", emb.embed_batch(df["text"].to_list())))
print(out)
print("first vec dim:", len(out[0, "vector"]))
```

---

## 17. Suitability for Lake4Rag

1. **Recommended for self-hosted production** when a workload spans multiple
   pipelines/services on the same GPU box — share TEI as a service.
2. **Air-gapped / on-prem**: TEI + pre-downloaded weights is the only
   real path; no API call needed.
3. **Drop-in OpenAI replacement**: configure `OpenAIEmbedder(base_url="http://tei:8080/v1")`
   and Lake4Rag pipelines just work.
4. **Pair with TEI Reranker** for full local retrieval stack.
5. **Pair with sparse SPLADE** for hybrid dense+sparse retrieval.

---

## 18. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Container OOM on first 32k-token request | Lower `--max-batch-tokens` to 8192 and retry. |
| `auto-truncate` disabled → 413 on long inputs | Add `--auto-truncate` if you want silent truncation. |
| Model not in TEI's supported architecture list | Check `--help` for the list; some Mistral-based embedders need `cuda-12.2+` and bf16. |
| Lake4Rag client timeout on cold model | Pre-warm with a dummy request after `docker run`. |
| Different embeddings vs sentence-transformers | TEI defaults to `--pooling cls`; some models expect `mean`. Verify in model card. |

---

## 19. Sources

- TEI repo — <https://github.com/huggingface/text-embeddings-inference>
- TEI docs — <https://huggingface.co/docs/text-embeddings-inference/>
- Quick tour — <https://huggingface.co/docs/text-embeddings-inference/quick_tour>
- Cloud Run deploy — <https://huggingface.co/docs/text-embeddings-inference/en/tei_cloud_run>
- v1.9.3 release notes — <https://github.com/huggingface/text-embeddings-inference/releases/tag/v1.9.3>

---

**Next**: `08-embedder-interface-design.md` for the unified Lake4Rag
`BaseEmbedder` ABC that wraps Voyage, OpenAI, Cohere, Azure, Jina, local
sentence-transformers, **and** TEI under a single Polars-native interface.
