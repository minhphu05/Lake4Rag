# Embedder module

The Embedder converts Silver chunks into Gold rows by calling an embedding API. The base class handles the boring-but-critical bits:

- Splitting a long list of texts into provider-friendly batches.
- Exponential-backoff retries on transient failures (via [`tenacity`](https://tenacity.readthedocs.io/)).
- Producing a Gold-shaped Polars DataFrame.

Concrete subclasses only implement `embed_batch(texts) -> list[list[float]]`.

## Built-in embedders

| Class | Models | Extra |
|---|---|---|
| `HashEmbedder` | Deterministic stub for tests / demos. | (built-in) |
| `VoyageEmbedder` | `voyage-2`, `voyage-3`, `voyage-large-2`, `voyage-code-2`, ... | `pip install lake4rag[voyage]` |
| `OpenAIEmbedder` | `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002` | `pip install lake4rag[openai]` |

## Voyage example

```python
from lake4rag.embedder import VoyageEmbedder

embedder = VoyageEmbedder(
    model="voyage-2",
    batch_size=128,           # Voyage caps at 128
    max_retries=5,
    input_type="document",    # or "query" for query-side embedding
)
pipeline.with_embedder(embedder)
```

Set `VOYAGE_API_KEY` in your environment, or pass `api_key=...` explicitly.

## OpenAI example

```python
from lake4rag.embedder import OpenAIEmbedder

embedder = OpenAIEmbedder(
    model="text-embedding-3-small",
    batch_size=128,
    max_retries=5,
)

# Truncated dimensions (Matryoshka-style) for `text-embedding-3-*`:
embedder = OpenAIEmbedder(model="text-embedding-3-large", dim=1024)
```

Set `OPENAI_API_KEY` (or pass `api_key=...`). For Azure OpenAI, also set `base_url=...`.

## Test stub

```python
from lake4rag.embedder import HashEmbedder

embedder = HashEmbedder(dim=128)   # deterministic, offline, no API
```

Same input always yields the same vector. Use it in unit tests, CI, or a notebook walk-through where you don't want to burn API credits.

## Writing a custom embedder

```python
from lake4rag.embedder.base import BaseEmbedder
import requests

class MyHostedEmbedder(BaseEmbedder):
    name = "my_hosted"
    model = "myco-embed-v1"
    dim = 1024
    batch_size = 64
    max_retries = 5

    def __init__(self, base_url: str, api_key: str):
        self._url = base_url.rstrip("/")
        self._key = api_key

    # Optional: include any provider-specific transient errors
    @property
    def RETRYABLE_EXCEPTIONS(self):
        return (TimeoutError, ConnectionError, requests.HTTPError)

    def embed_batch(self, texts):
        r = requests.post(
            f"{self._url}/embed",
            json={"model": self.model, "inputs": texts},
            headers={"Authorization": f"Bearer {self._key}"},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["embeddings"]
```

That's it. Everything else (batching the inputs, retrying on `5xx`, building the Gold DataFrame) is provided by the base class.

## Smart skipping

The pipeline does **not** call your embedder for chunks already present in Gold with a matching `(chunk_id, content_hash)`. So:

- Re-running on an unchanged corpus calls `embed_batch` zero times.
- Editing one paragraph in one document re-embeds only the affected chunk(s).
- Swapping models forces a full re-embedding of Gold (because `model` becomes a tracked column) -- which is exactly what you want when you upgrade.

## Rate limiting & backoff

`BaseEmbedder` wires up `tenacity` with:

- `stop_after_attempt(max_retries)`
- `wait_exponential_jitter(initial=backoff_initial, max=backoff_max)`
- `retry_if_exception_type(self.RETRYABLE_EXCEPTIONS)`

The `RETRYABLE_EXCEPTIONS` tuple is the integration point: subclasses include their SDK's transient error types so we don't accidentally retry an authentication failure.

## Async / parallel

The default base class is synchronous. If you embed at very high throughput, you have two options:

1. Run multiple pipelines in parallel, each pointed at a slice of the corpus.
2. Subclass and override `BaseEmbedder.embed` to issue requests concurrently with `asyncio.gather` / a thread pool. Make sure to respect the provider's per-key rate limit.

Native async is on the roadmap for 0.2.
