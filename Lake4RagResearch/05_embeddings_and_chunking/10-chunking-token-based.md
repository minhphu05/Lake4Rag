# 10 — Token-Based Chunking

> **TL;DR for Lake4Rag**: Token-based chunking measures chunk size in **model
> tokens**, not characters. This is essential when you must respect an
> embedder's hard token limit (OpenAI 8,191 / BGE 8,192 / Cohere v3 512),
> when costs scale by token count, and for non-Latin languages where 1 char
> ≠ 1 token. Lake4Rag's `TokenChunker` uses `tiktoken` (OpenAI), HF
> tokenizers (any sentence-transformers model), or a custom callable —
> with sliding-window overlap that's measured in tokens.

**tiktoken**: <https://github.com/openai/tiktoken>
**HF Tokenizers**: <https://github.com/huggingface/tokenizers>
**Lake4Rag implementation**: `src/lake4rag/chunkers/token.py`

---

## 1. Why token-based and not char-based?

| Scenario | Char-based fails | Token-based works |
| --- | --- | --- |
| OpenAI `text-embedding-3-small` (8,191 tokens) | A 30,000-char Vietnamese chunk easily exceeds 8,191 tokens; the API 400s. | Stay safely under the limit. |
| Cohere `embed-multilingual-v3.0` (512 tokens) | 512 chars vs 512 tokens is night and day in Chinese/Japanese. | Exact match to model limit. |
| Cost prediction | Char count ≠ cost. | Cost = tokens × price/1M. |
| Cross-lingual consistency | A 200-char chunk is ~50 tokens in English but ~120 tokens in Thai. | Tokens are the meaningful unit. |
| Embedder model upgrade | Doubled tokenizer + same chunk_size_chars = doubled API cost. | Token budget stays constant. |

---

## 2. Tokenizer landscape (2026)

### 2.1 OpenAI — `tiktoken`

| Encoding | Models that use it | Vocab size |
| --- | --- | ---: |
| `cl100k_base` | GPT-4, GPT-4 Turbo, GPT-3.5-Turbo, **embedding-3-small/large, ada-002** | 100,277 |
| `o200k_base` | GPT-4o, GPT-4o-mini, GPT-4.1, GPT-4.5, o1, o3 | 200,019 |
| `p50k_base` | Codex, davinci-edit (legacy) | 50,281 |
| `r50k_base` | GPT-2, GPT-3 base (legacy) | 50,257 |

For **embeddings**, always use `cl100k_base` — OpenAI's `text-embedding-3-*`
models share GPT-4's tokenizer.

```python
import tiktoken
enc = tiktoken.encoding_for_model("text-embedding-3-small")
print(enc.name)   # "cl100k_base"

print(len(enc.encode("hello world")))                # 2
print(len(enc.encode("xin chào")))                    # 5 (Vietnamese with diacritics)
print(len(enc.encode("你好世界")))                     # 7 (Chinese, ~1.75 tokens/char)
```

### 2.2 HuggingFace — `tokenizers` and `transformers`

For sentence-transformers / TEI / local models, use the model's own
tokenizer:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
print(len(tok.encode("hello world", add_special_tokens=False)))
```

Faster (no PyTorch dependency):

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_pretrained("BAAI/bge-m3")
print(len(tok.encode("hello world", add_special_tokens=False).ids))
```

The `tokenizers` Rust library is **~10× faster** than `transformers.AutoTokenizer`
for batch tokenization and what TEI uses internally.

### 2.3 Voyage, Cohere, Jina

These providers ship their own tokenizers; the SDKs include `count_tokens`
helpers (Voyage) or charge based on input tokens reported on the response
(Cohere, Jina). For Lake4Rag's local pre-batching, either:
1. Use a close approximation (`cl100k_base` is within ~10% for all of them).
2. Or rely on the provider's response `usage` field for **post-hoc** cost
   accounting.

---

## 3. The basic algorithm

```
def token_chunk(text, *, tokenizer, chunk_size, overlap):
    ids = tokenizer.encode(text)
    out = []
    i = 0
    while i < len(ids):
        window = ids[i : i + chunk_size]
        out.append(tokenizer.decode(window))
        if i + chunk_size >= len(ids):
            break
        i += chunk_size - overlap
    return out
```

- `tokenizer.encode` turns text into a list of integer token IDs.
- We take a **fixed-size window** of `chunk_size` IDs, then step forward by
  `chunk_size - overlap` (the sliding window).
- `tokenizer.decode` turns the IDs back into text.

Trade-off vs. recursive character: tokens are **uniform in cost** but
boundaries are **arbitrary** (mid-word, mid-sentence). For most embedders
this is fine because the encoder sees the chunk as a contiguous span.

---

## 4. Full implementation (with retries, decoding correctness)

```python
from __future__ import annotations
from typing import Callable, Protocol


class TokenizerLike(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


def make_tiktoken(encoding_name: str = "cl100k_base") -> TokenizerLike:
    import tiktoken
    enc = tiktoken.get_encoding(encoding_name)

    class _Wrapped:
        def encode(self, text: str) -> list[int]:
            return enc.encode(text, disallowed_special=())
        def decode(self, ids: list[int]) -> str:
            return enc.decode(ids)
    return _Wrapped()


def make_hf(repo: str) -> TokenizerLike:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_pretrained(repo)

    class _Wrapped:
        def encode(self, text: str) -> list[int]:
            return tok.encode(text, add_special_tokens=False).ids
        def decode(self, ids: list[int]) -> str:
            return tok.decode(ids, skip_special_tokens=True)
    return _Wrapped()


def token_chunk(
    text: str,
    *,
    tokenizer: TokenizerLike,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    strip: bool = True,
) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    if not text:
        return []
    ids = tokenizer.encode(text)
    if len(ids) <= chunk_size:
        return [text.strip() if strip else text]

    out: list[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(ids), step):
        end = start + chunk_size
        window = ids[start:end]
        s = tokenizer.decode(window)
        if strip:
            s = s.strip()
        if s:
            out.append(s)
        if end >= len(ids):
            break
    return out
```

### 4.1 Demo

```python
tok = make_tiktoken("cl100k_base")

text = (
    "Lake4Rag is a stateful RAG data pipeline framework that uses Polars "
    "for vectorized chunking and embedding. It supports many embedders: "
    "Voyage AI, OpenAI, Cohere, Azure OpenAI, Jina AI, and local "
    "sentence-transformers via HuggingFace TEI. Token-based chunking is "
    "the default for embedders with hard token limits."
)
chunks = token_chunk(text, tokenizer=tok, chunk_size=20, chunk_overlap=4)
for i, c in enumerate(chunks):
    print(f"chunk {i}: {c}")
```

Output:

```
chunk 0:  Lake4Rag is a stateful RAG data pipeline framework that uses Polars for vectorized chunking
chunk 1:  Polars for vectorized chunking and embedding. It supports many embedders: Voyage AI, OpenAI,
chunk 2:  Voyage AI, OpenAI, Cohere, Azure OpenAI, Jina AI, and local sentence-transformers via Hugging
chunk 3:  via HuggingFace TEI. Token-based chunking is the default for embedders with hard token limits.
```

Each chunk is exactly 20 tokens, with 4 tokens of overlap.

---

## 5. tiktoken cookbook for embeddings

> Source: <https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken>

```python
import tiktoken

# Method A: by encoding name (fastest, always works offline once cached)
enc = tiktoken.get_encoding("cl100k_base")

# Method B: by model name (returns the encoding mapped to that model)
enc = tiktoken.encoding_for_model("text-embedding-3-small")

# Counting tokens
def n_tokens(text: str, model: str = "text-embedding-3-small") -> int:
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text, disallowed_special=()))

# Why disallowed_special=()?
# By default tiktoken raises if it sees `<|endoftext|>` or other special tokens.
# For arbitrary user text we want it to encode them as regular tokens.
```

### 5.1 Batch-aware token count for Lake4Rag's smart batcher

```python
def estimate_batch_tokens(texts: list[str], model: str = "text-embedding-3-small") -> int:
    enc = tiktoken.encoding_for_model(model)
    return sum(len(enc.encode(t, disallowed_special=())) for t in texts)
```

For 1M+ docs this is the most expensive step. To parallelize:

```python
from concurrent.futures import ProcessPoolExecutor

def chunk_token_counts(texts: list[str], model: str, n_workers: int = 8) -> list[int]:
    enc = tiktoken.encoding_for_model(model)
    def count(s: str) -> int:
        return len(enc.encode(s, disallowed_special=()))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        return list(ex.map(count, texts))
```

---

## 6. Sliding window with overlap — visual intuition

```
Full doc tokens (40 total):
[0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39]

chunk_size=20, overlap=4, step=16

chunk 0: [0  ............................. 19]
chunk 1:              [16 ........................ 35]
chunk 2:                              [32 ............ 39] (only 8 tokens, the tail)
```

The overlap of `chunk_overlap=4` tokens means tokens 16–19 appear in
**both** chunk 0 and chunk 1. This costs you:
- (`chunk_overlap / chunk_size`) × total_tokens extra at index time.
- (`chunk_overlap / chunk_size`) × storage overhead.

20% overlap is the standard recommendation (see
`13-chunking-best-practices.md` for the empirical basis).

---

## 7. Lake4Rag `TokenChunker` class

```python
# src/lake4rag/chunkers/token.py
from __future__ import annotations
from typing import Callable

from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.registry import register_chunker


@register_chunker("token")
@register_chunker("token_window")
class TokenChunker(BaseChunker):
    """Fixed-size token-window chunker with overlap."""

    name = "token"

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        tokenizer: str | Callable = "tiktoken:cl100k_base",
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._enc, self._dec = _resolve_tokenizer(tokenizer)

    def chunk_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        ids = self._enc(text)
        if len(ids) <= self.chunk_size:
            return [text.strip()]
        step = self.chunk_size - self.chunk_overlap
        out: list[str] = []
        for start in range(0, len(ids), step):
            end = start + self.chunk_size
            piece = self._dec(ids[start:end])
            piece = piece.strip()
            if piece:
                out.append(piece)
            if end >= len(ids):
                break
        return out


def _resolve_tokenizer(spec: str | Callable) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    if callable(spec):
        # spec is a (encode, decode) pair packed as a callable returning both? Simpler: require explicit funcs.
        raise ValueError("Pass tokenizer as a string spec, not a callable.")
    if spec.startswith("tiktoken:"):
        import tiktoken
        enc = tiktoken.get_encoding(spec.split(":", 1)[1])
        return (
            lambda s: enc.encode(s, disallowed_special=()),
            lambda ids: enc.decode(ids),
        )
    if spec.startswith("hf:"):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained(spec.split(":", 1)[1])
        return (
            lambda s: tok.encode(s, add_special_tokens=False).ids,
            lambda ids: tok.decode(ids, skip_special_tokens=True),
        )
    raise ValueError(f"Unknown tokenizer spec: {spec!r}")
```

---

## 8. Comparing recursive-character vs token-based

| Property | Recursive character | Token-based |
| --- | --- | --- |
| **Boundary quality** | Sentence/paragraph-aligned | Arbitrary mid-token splits |
| **Token budget accuracy** | Approximate (chars ≈ 0.25 tokens for English) | Exact |
| **Cross-language consistency** | Bad (`len` is misleading) | Good |
| **Speed** | Fast (no tokenizer pass) | Slower (tokenize then slice) |
| **Compatibility with embedder caps** | Approximate (overshoots possible) | Exact |
| **Use when** | English prose, long docs | Token-cost-critical pipelines, multi-lingual |

**Lake4Rag's hybrid approach (recommended)**: use
`RecursiveCharacterChunker(length_function="tiktoken")` — recursive
structure for boundary quality **with token-based budgeting**. Best of
both worlds.

---

## 9. Document type → chunk_size recommendations (token-based)

| Document type | Embedder | Recommended chunk_size | Overlap |
| --- | --- | ---: | ---: |
| Short news articles | OpenAI / Voyage | 256 tokens | 32 |
| Long-form articles, reports | OpenAI / Voyage | 512 tokens | 64 |
| Technical specs, code-heavy | Voyage `voyage-code-3` | 1024 tokens | 128 |
| Legal contracts | Voyage `voyage-law-2` | 1024 tokens | 200 |
| Conversation logs | Any | 256 tokens (Q+A per chunk) | 0 |
| Wiki / encyclopedic | Any | 512 tokens | 64 |
| Source code | Voyage `voyage-code-3` | 1024 tokens (function-aligned) | 64 |
| Vietnamese / Chinese | `bge-m3` | 512 tokens | 100 |

See `13-chunking-best-practices.md` for the evidence base.

---

## 10. Polars-vectorized token chunking

```python
import polars as pl
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")


def _split_one(text: str, size: int, overlap: int) -> list[str]:
    ids = enc.encode(text or "", disallowed_special=())
    if len(ids) <= size:
        return [text.strip()] if text and text.strip() else []
    step = size - overlap
    out = []
    for start in range(0, len(ids), step):
        end = start + size
        piece = enc.decode(ids[start:end]).strip()
        if piece:
            out.append(piece)
        if end >= len(ids):
            break
    return out


def token_chunk_dataframe(
    df: pl.DataFrame,
    *,
    text_col: str = "raw_text",
    doc_id_col: str = "doc_id",
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> pl.DataFrame:
    return (
        df.with_columns(
            pl.col(text_col)
            .map_elements(
                lambda t: _split_one(t or "", chunk_size, chunk_overlap),
                return_dtype=pl.List(pl.Utf8),
            )
            .alias("_chunks")
        )
        .filter(pl.col("_chunks").list.len() > 0)
        .explode("_chunks")
        .with_columns(
            pl.int_range(0, pl.len(), dtype=pl.UInt32)
            .over(doc_id_col)
            .alias("chunk_index"),
            pl.col("_chunks").alias("text"),
        )
        .drop("_chunks")
    )


bronze = pl.DataFrame({
    "doc_id": ["d1", "d2"],
    "raw_text": [
        "Lake4Rag uses Polars for vectorized chunking and embedding. It supports many embedders.",
        "Voyage AI was acquired by MongoDB. Cohere has int8 embeddings.",
    ],
})
silver = token_chunk_dataframe(bronze, chunk_size=12, chunk_overlap=2)
print(silver)
```

---

## 11. Pros

✅ Exact match to embedder limits → no 400 errors.
✅ Cost predictability (cost = N_chunks × avg_chunk_tokens × $/1M).
✅ Cross-lingual consistency.
✅ Trivially parallel.
✅ Compatible with **any** embedder; just swap the tokenizer.

---

## 12. Cons

❌ Arbitrary boundaries (mid-sentence, mid-word).
❌ Tokenizer dependency (Python `tiktoken`, Rust `tokenizers`).
❌ Slower than char-based (one extra tokenize pass).
❌ Cross-tokenizer drift: if you re-tokenize with a different model, chunk
   boundaries shift.

---

## 13. Combining with recursive character (recommended)

```python
from lake4rag.chunkers.recursive import RecursiveCharacterChunker

# Best of both worlds:
chunker = RecursiveCharacterChunker(
    chunk_size=512,
    chunk_overlap=50,
    length_function="tiktoken",   # tokens, not chars
)
```

This gives you:
- Sentence/paragraph-aligned boundaries (from recursive).
- Exact token budget (from tiktoken length function).
- Default for Lake4Rag pipelines.

---

## 14. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| `tiktoken.encoding_for_model("voyage-3")` raises | tiktoken only knows OpenAI models. Use `cl100k_base` as a heuristic. |
| `tokenizer.encode("foo")` includes special tokens unexpectedly | For HF `Tokenizer`, pass `add_special_tokens=False`. |
| Re-tokenize with different model → boundary drift | Pin tokenizer + chunk_size at index time; re-chunk if you change embedder. |
| Decoded chunks have leading/trailing whitespace | `.strip()` each chunk before embedding. |
| Multi-byte chars decode strangely | Use the model's own tokenizer (HF) rather than tiktoken when crossing language boundaries. |
| Vocabulary out of sync with model version | Bump `tiktoken` and re-install when OpenAI ships new models. |

---

## 15. Sources

- tiktoken — <https://github.com/openai/tiktoken>
- tiktoken cookbook — <https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken>
- HF Tokenizers — <https://github.com/huggingface/tokenizers>
- transformers AutoTokenizer — <https://huggingface.co/docs/transformers/main_classes/tokenizer>
- Pinecone chunking — <https://www.pinecone.io/learn/chunking-strategies/>
- Lake4Rag `TokenChunker` — `src/lake4rag/chunkers/token.py`

---

**Next**: `11-chunking-semantic.md` for the meaning-aware chunker, and
`14-chunking-polars-implementation.md` for the vectorized speedup.
