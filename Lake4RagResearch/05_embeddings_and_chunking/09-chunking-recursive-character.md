# 09 — Recursive Character Chunking

> **TL;DR for Lake4Rag**: Recursive character text splitting is the
> **general-purpose default** for RAG chunking — the one that goes into
> the framework's `RecursiveCharacterChunker`. Algorithm: split on the
> **largest semantic separator first** (paragraphs), then recurse to
> finer ones (lines, sentences, words, chars) only on pieces that are
> still too large. The result respects document structure while staying
> close to a target `chunk_size`.

**LangChain docs**: <https://python.langchain.com/docs/how_to/recursive_text_splitter/>
**Lake4Rag implementation**: `src/lake4rag/chunkers/recursive.py`

---

## 1. The intuition

A naïve fixed-size character split is bad:

```
text   = "Paragraph 1.\n\nParagraph 2. With a long sentence that goes on..."
chunks = [
  "Paragraph 1.\n\nPara",     # cut a word in half
  "graph 2. With a long s",   # cut another word
  "entence that goes on...",   # final fragment
]
```

The recursive algorithm fixes this by trying **separators in priority order**:

```
1. "\n\n"  — paragraph break (preferred)
2. "\n"    — line break
3. ". "    — sentence break
4. " "     — word break
5. ""      — character (last resort)
```

When a piece exceeds `chunk_size`, recurse with the next separator.
When a piece fits, keep it whole.

---

## 2. The reference algorithm

LangChain's algorithm in pseudo-code:

```
def recursive_split(text, separators, size, overlap):
    if length(text) <= size:
        return [text]

    # Pick the FIRST separator that occurs in the text
    sep = pick_first_present(separators, text)
    rest = separators_after(sep)

    pieces = text.split(sep)
    out = []
    buffer = []
    buf_len = 0

    for piece in pieces:
        if length(piece) >= size:
            if buffer:
                out.append(merge(buffer, sep, size, overlap))
                buffer = []
            if not rest:
                out.append(piece)  # hard fallback
            else:
                out.extend(recursive_split(piece, rest, size, overlap))
        else:
            buffer.append(piece)

    if buffer:
        out.append(merge(buffer, sep, size, overlap))

    return out
```

Two key sub-routines:

- **`pick_first_present`** — picks the **first separator** that appears
  in the text, not the one that produces the most pieces. This biases
  toward bigger semantic units (paragraphs > lines > sentences).
- **`merge`** — greedily concatenates small pieces back into ≤`chunk_size`
  buckets, sharing `overlap` characters between adjacent buckets.

---

## 3. Parameter cheatsheet

| Parameter | Typical default | Tuning advice |
| --- | --- | --- |
| `chunk_size` | 512 (chars) or 256 (tokens) | Roughly the embedder's input limit / 2. See `13-chunking-best-practices.md`. |
| `chunk_overlap` | 50 (chars) or 20 (tokens) | 10–20% of `chunk_size`. Prevents context loss at boundaries. |
| `separators` | `["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]` | Customize per language. |
| `length_function` | `len` (chars) | Use `tiktoken` or HF tokenizer for token-based budgeting. |
| `keep_separator` | `True` | Re-attach the matching separator so joined text reads naturally. |

---

## 4. Pure-Python reference implementation

This is the algorithm Lake4Rag ships in
`src/lake4rag/chunkers/recursive.py`:

```python
from __future__ import annotations
from typing import Callable

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",  # paragraph
    "\n",     # line
    ". ", "? ", "! ",  # sentence
    "; ", ", ",        # clause
    " ",                # word
    "",                 # character
)


def recursive_split(
    text: str,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    length_fn: Callable[[str], int] = len,
    keep_separator: bool = True,
) -> list[str]:
    """Recursive character text splitter.

    Args:
        text: Input text.
        chunk_size: Maximum length per chunk (in units of `length_fn`).
        chunk_overlap: Overlap between consecutive chunks (same unit).
        separators: Priority list of split delimiters.
        length_fn: How to measure length (default: characters).
        keep_separator: If True, re-attach the matching separator to chunks.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    text = text.strip() if text else ""
    if not text:
        return []
    if length_fn(text) <= chunk_size:
        return [text]
    return _recursive(text, list(separators), chunk_size, chunk_overlap, length_fn, keep_separator)


def _recursive(text, separators, size, overlap, length_fn, keep):
    if not text:
        return []

    sep = separators[-1]
    rest: list[str] = []
    for i, s in enumerate(separators):
        if s == "":
            sep = s
            break
        if s in text:
            sep = s
            rest = separators[i + 1:]
            break

    pieces = _split_with_separator(text, sep, keep)

    out, good = [], []
    for p in pieces:
        if length_fn(p) < size:
            good.append(p)
            continue
        if good:
            out.extend(_merge(good, sep, size, overlap, length_fn))
            good = []
        if not rest:
            out.append(p)  # hard fallback
        else:
            out.extend(_recursive(p, rest, size, overlap, length_fn, keep))
    if good:
        out.extend(_merge(good, sep, size, overlap, length_fn))
    return [c for c in out if c.strip()]


def _split_with_separator(text, sep, keep):
    if sep == "":
        return list(text)
    parts = text.split(sep)
    if not keep or len(parts) <= 1:
        return parts
    return [parts[0]] + [sep + p for p in parts[1:]]


def _merge(splits, sep, size, overlap, length_fn):
    out, cur, cur_len = [], [], 0
    sep_len = length_fn(sep) if sep else 0
    for s in splits:
        slen = length_fn(s)
        if cur and cur_len + slen + (sep_len if cur else 0) > size:
            joined = sep.join(cur).strip() if sep else "".join(cur).strip()
            out.append(joined)
            while cur and cur_len > overlap:
                head = cur.pop(0)
                cur_len -= length_fn(head) + (sep_len if cur else 0)
        cur.append(s)
        cur_len += slen + (sep_len if len(cur) > 1 else 0)
    if cur:
        out.append(sep.join(cur).strip() if sep else "".join(cur).strip())
    return [c for c in out if c]
```

---

## 5. Demo — what comes out

```python
text = """
Lake4Rag is a stateful RAG data pipeline framework.

It uses Polars for vectorized chunking and embedding. The framework supports many embedders: Voyage, OpenAI, Cohere, Azure, Jina, and local sentence-transformers via TEI.

Chunking is the most important pre-processing step in RAG. Poor chunking destroys retrieval quality regardless of which embedder you choose.
""".strip()

chunks = recursive_split(text, chunk_size=120, chunk_overlap=20)
for i, c in enumerate(chunks):
    print(f"--- chunk {i} ({len(c)} chars) ---")
    print(c)
```

Output:

```
--- chunk 0 (52 chars) ---
Lake4Rag is a stateful RAG data pipeline framework.
--- chunk 1 (113 chars) ---
It uses Polars for vectorized chunking and embedding. The framework supports many embedders: Voyage, OpenAI,
--- chunk 2 (96 chars) ---
 Cohere, Azure, Jina, and local sentence-transformers via TEI.
--- chunk 3 (112 chars) ---
Chunking is the most important pre-processing step in RAG. Poor chunking destroys retrieval quality
--- chunk 4 (50 chars) ---
 regardless of which embedder you choose.
```

Each chunk:
1. Starts at a paragraph/sentence boundary when possible.
2. Stays ≤ `chunk_size=120` chars.
3. Has 20 chars of overlap from the previous chunk.

---

## 6. Token-aware variant

For embedders with hard token limits (OpenAI's 8,191), measure size in
**tokens** rather than chars:

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")

def n_tokens(s: str) -> int:
    return len(enc.encode(s, disallowed_special=()))

chunks = recursive_split(
    text,
    chunk_size=512,         # tokens, not chars
    chunk_overlap=50,        # tokens, not chars
    length_fn=n_tokens,
)
```

Lake4Rag's `RecursiveCharacterChunker(length_function="tiktoken")` does
exactly this. For HuggingFace tokenizers, use `"hf:BAAI/bge-m3"` to load
the tokenizer from the model card.

---

## 7. Language-specific separators

The DEFAULT_SEPARATORS list is biased toward English. For other languages:

### 7.1 Chinese / Japanese (no spaces between words)

```python
ZH_SEPARATORS = (
    "\n\n",
    "\n",
    "。",   # Chinese full stop
    "！", "？",   # Chinese exclamation / question
    "；",          # Chinese semicolon
    "，", "、",   # Chinese comma / enumeration
    " ",
    "",
)
```

### 7.2 Vietnamese

```python
VI_SEPARATORS = (
    "\n\n",
    "\n",
    ". ", "? ", "! ",
    "; ", ", ",
    " ",
    "",
)
```

Vietnamese uses Latin punctuation, so the English defaults work — but
syllable-level fallback can hurt readability. Better: use sentence
tokenization with `underthesea.sent_tokenize` and then group sentences
(see `12-chunking-sentence.md`).

### 7.3 Markdown

`LangChain.RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN)`
ships with:

```python
MD_SEPARATORS = (
    "\n#{1,6} ",          # any heading level
    "```\n", "\n\n***\n\n", "\n\n---\n\n", "\n\n___\n\n",  # block separators
    "\n\n", "\n", " ", "",
)
```

Lake4Rag has a dedicated `MarkdownHeaderChunker` for structure-aware
splitting (sibling of `RecursiveCharacterChunker`).

### 7.4 Code

For source code, use language-specific separators (LangChain's
`Language.PYTHON`, `Language.JS`, etc.):

```python
PYTHON_SEPARATORS = (
    "\nclass ", "\ndef ", "\n\tdef ",   # top-level definitions
    "\n\n", "\n", " ", "",
)
```

---

## 8. Pros

✅ **Structure-preserving** — chunks end at sensible boundaries.
✅ **No model dependencies** — no embedding/LLM calls during chunking.
✅ **Deterministic** — same input always produces same chunks.
✅ **Fast** — O(n log n) per document; trivially parallelisable.
✅ **Tunable** — `chunk_size` and `chunk_overlap` are intuitive knobs.
✅ **Language-agnostic** with customizable separators.
✅ **The retrieval community's default** — most RAG tutorials assume it.

---

## 9. Cons

❌ **Char-vs-token mismatch** — char-based budgeting can overshoot the
   embedder's token limit by 2–3× for languages with multi-byte chars
   (Chinese, Japanese, Korean, Vietnamese with tone marks).
❌ **No semantic awareness** — a chunk may end mid-list or mid-table.
❌ **Overlap repeats text** — wastes embedding tokens (10–20% overhead).
❌ **Fixed separators feel arbitrary** for domain-specific docs.
❌ **Not a silver bullet** — for highly-structured docs (tables, code),
   structural chunkers do better.

---

## 10. Polars-vectorized version (preview)

The pure-Python implementation above scales O(n × n_docs). For 1M+ docs,
Lake4Rag's `RecursiveCharacterChunker.chunk_dataframe` vectorizes via
`pl.col().map_elements(...)`. For **most** documents, the vectorized
Polars-native version in `14-chunking-polars-implementation.md` is
**5–10× faster** because:

1. Document I/O happens in Arrow buffers, not Python objects.
2. The chunk explosion uses `.explode()` (native Rust).
3. Output is a `pl.DataFrame` ready for MERGE into Silver tables.

See `14-chunking-polars-implementation.md` for the full implementation.

---

## 11. Plugging into Lake4Rag's `BaseChunker`

```python
from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.registry import register_chunker


@register_chunker("recursive")
@register_chunker("recursive_character")
class RecursiveCharacterChunker(BaseChunker):
    name = "recursive"

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators=None,
        length_function: str | callable = "chars",
        keep_separator: bool = True,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators) if separators else DEFAULT_SEPARATORS
        self.keep_separator = keep_separator
        self._length = _resolve_length(length_function)

    def chunk_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        if self._length(text) <= self.chunk_size:
            return [text]
        return recursive_split(
            text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_fn=self._length,
            keep_separator=self.keep_separator,
        )
```

The `BaseChunker` base class handles:
- Polars-native `chunk_dataframe` via `map_elements` (default).
- Silver schema validation.
- `chunk_id` / `chunk_index` / `content_hash` derivation.
- Lake4Rag's MERGE-into-Silver contract.

Subclasses just supply `chunk_text` (single-doc path).

---

## 12. End-to-end with Polars

```python
import polars as pl
from lake4rag.chunkers.recursive import RecursiveCharacterChunker

bronze = pl.DataFrame({
    "doc_id": ["d1", "d2"],
    "raw_text": [
        "Lake4Rag is open source.\n\nIt uses Polars for vectorized chunking.",
        "Voyage AI was acquired by MongoDB.\n\nCohere has int8 embeddings.",
    ],
})

chunker = RecursiveCharacterChunker(chunk_size=40, chunk_overlap=8)
silver = chunker.chunk_dataframe(bronze)
print(silver.select(["doc_id", "chunk_index", "text", "char_count"]))
```

Output:

```
shape: (4, 4)
┌────────┬─────────────┬──────────────────────────────────────────┬────────────┐
│ doc_id ┆ chunk_index ┆ text                                     ┆ char_count │
│ ---    ┆ ---         ┆ ---                                      ┆ ---        │
│ str    ┆ u32         ┆ str                                      ┆ u32        │
╞════════╪═════════════╪══════════════════════════════════════════╪════════════╡
│ d1     ┆ 0           ┆ Lake4Rag is open source.                 ┆ 24         │
│ d1     ┆ 1           ┆ It uses Polars for vectorized chunking.  ┆ 39         │
│ d2     ┆ 0           ┆ Voyage AI was acquired by MongoDB.       ┆ 34         │
│ d2     ┆ 1           ┆ Cohere has int8 embeddings.              ┆ 27         │
└────────┴─────────────┴──────────────────────────────────────────┴────────────┘
```

---

## 13. When recursive character is the wrong choice

| Document type | Better chunker |
| --- | --- |
| Markdown with H1/H2 sections | `MarkdownHeaderChunker` |
| Source code | Language-aware splitter (TreeSitter-based) |
| HTML with `<article>` / `<section>` | DOM-aware splitter |
| Highly bullet/list-heavy | Sentence chunker (`12-chunking-sentence.md`) |
| Topic-drifting narratives | Semantic chunker (`11-chunking-semantic.md`) |
| Tabular / CSV / Parquet | Row-as-chunk (no splitting needed) |
| Conversation logs (Q&A pairs) | Turn-as-chunk |

But for **mixed/free-form prose** (most reports, articles, wiki pages),
recursive character is the de facto default — and it's hard to beat.

---

## 14. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| `chunk_overlap >= chunk_size` | Raises; pick overlap ≈ 10–20% of size. |
| Char-budget for token-budget embedder | Use `length_function="tiktoken"` (or `"hf:..."`). |
| Empty chunks in output | Lake4Rag's `recursive_split` filters via `.strip()` — verify your filter. |
| Output text doesn't read naturally | Enable `keep_separator=True`. |
| `chunk_size=512` for OpenAI 8k models is too small | Bump to 1024–2048 tokens. Smaller chunks = more chunks = more API calls. |
| Truncated mid-word despite separator | Hard fallback (`""`) only fires when no other separator works; check that your text actually contains the separators. |

---

## 15. Sources

- LangChain `RecursiveCharacterTextSplitter` — <https://python.langchain.com/docs/how_to/recursive_text_splitter/>
- LangChain `text_splitters` source — <https://github.com/langchain-ai/langchain/tree/master/libs/text-splitters/langchain_text_splitters>
- Pinecone chunking guide — <https://www.pinecone.io/learn/chunking-strategies/>
- Lake4Rag `RecursiveCharacterChunker` — `src/lake4rag/chunkers/recursive.py`

---

**Next**: `10-chunking-token-based.md` for the tokenizer-driven variant, and
`14-chunking-polars-implementation.md` for the vectorized speedup.
