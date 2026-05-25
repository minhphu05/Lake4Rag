# Processor module (Polars)

The Processor is the **performance heart** of Lake4Rag. It turns Bronze rows into Silver chunks using vectorized Polars expressions instead of row-by-row Python loops.

## `PolarsProcessor`

```python
from lake4rag.processors import PolarsProcessor

processor = PolarsProcessor(
    chunk_size=512,
    chunk_overlap=50,
    strategy="recursive",       # or "token", "semantic"
    normalize_whitespace=True,
    min_chunk_chars=16,
)
```

| Parameter | Default | Notes |
|---|---|---|
| `chunk_size` | 512 | Characters (or tokens, for `strategy="token"`). |
| `chunk_overlap` | 50 | Must be `< chunk_size`. |
| `strategy` | `"recursive"` | `recursive` / `token` / `semantic`. |
| `normalize_whitespace` | `True` | Collapse runs of spaces/tabs and 3+ blank lines. |
| `min_chunk_chars` | 16 | Drop chunks smaller than this. |
| `chunker` | `None` | Pre-built chunker instance; overrides `strategy`. |

## Chunking strategies

### `recursive` (default)

Splits text on a hierarchy of separators (paragraph -> line -> sentence -> word -> character) and greedily packs the pieces up to `chunk_size`. Inspired by LangChain's `RecursiveCharacterTextSplitter`, but rewritten dependency-free.

Best for general prose. Predictable, fast, no extra deps.

### `token`

Splits text into chunks of approximately `chunk_size` *tokens*, where "tokens" are defined by [`tiktoken`](https://github.com/openai/tiktoken) (defaults to `cl100k_base`, the encoding used by OpenAI / Voyage). Falls back to a whitespace tokeniser if `tiktoken` is not installed.

Best when the downstream model has a strict token budget per query and you want chunks of comparable token cost.

```bash
pip install "lake4rag[tokenizers]"
```

### `semantic`

A lightweight, paragraph-respecting greedy packer. It never splits a paragraph in half (unless the paragraph itself exceeds `chunk_size`) and tries to pack as many full paragraphs as fit.

Best for documents with strong paragraph structure (legal texts, reports, articles). For *true* embedding-based semantic chunking, subclass `SemanticChunker.split` with your own logic.

## Why Polars?

Three reasons:

1. **Speed**: Polars is written in Rust and uses Apache Arrow's columnar layout. Cleaning a million rows of text takes seconds, not minutes.
2. **Multi-threading by default**: no `multiprocessing` dance required.
3. **Zero-copy hand-off to delta-rs**: Polars and `delta-rs` share Arrow buffers, so writing the Silver table is essentially a pointer swap.

We avoid `df.iter_rows()` (Python loop) anywhere it matters. The only per-row Python call is the chunker itself, applied via `pl.Expr.map_elements` -- and even that runs in parallel under the GIL where possible.

## Customising the cleaner

If your corpus has weird artefacts (page numbers, headers/footers, OCR noise), subclass `PolarsProcessor._clean_text`:

```python
import polars as pl
from lake4rag.processors import PolarsProcessor

class LegalCleaner(PolarsProcessor):
    def _clean_text(self, df: pl.DataFrame) -> pl.DataFrame:
        df = super()._clean_text(df)
        return df.with_columns(
            pl.col("raw_text")
              .str.replace_all(r"Page \d+ of \d+", "")
              .str.replace_all(r"^\s*\d+\s*$", "", literal=False)
              .alias("raw_text")
        )

pipeline.with_processor(LegalCleaner(chunk_size=512))
```

Stay vectorized. If you find yourself reaching for `df.map_rows(...)`, you're almost certainly leaving 10x performance on the table.

## Custom chunker

```python
from lake4rag.processors import PolarsProcessor

class MyChunker:
    name = "my_chunker"
    def split(self, text: str) -> list[str]:
        return [text[i:i+200] for i in range(0, len(text), 200)]

pipeline.with_processor(PolarsProcessor(chunker=MyChunker()))
```

The framework only requires that `chunker.split(text) -> list[str]`. Everything else (chunk_id generation, hashing, schema validation) is handled for you.
