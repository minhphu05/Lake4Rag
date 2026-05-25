# 13 — Chunking Best Practices

> **TL;DR for Lake4Rag**: There's **no universally best chunking strategy** —
> it depends on document type, embedder, language, and the downstream RAG
> pattern. This document gives you a **decision tree**, **parameter
> defaults** that work in 80% of cases, and the **research evidence**
> behind them. The biggest single win in 2024–2025 was Anthropic's
> **Contextual Retrieval** (chunking + LLM-generated context + BM25 +
> rerank) which cut top-20 retrieval failures by 67%.

---

## 1. The decision tree

```
┌── Is your document highly STRUCTURED? ──────────────────────────────┐
│                                                                     │
├─ Markdown / HTML with headers ────► MarkdownHeaderChunker            │
├─ Source code ─────────────────────► AST/TreeSitter chunker          │
├─ CSV / Parquet (one row = one fact) ► row-as-chunk (no splitting)    │
├─ Conversation logs / Q&A ────────► turn-as-chunk                     │
└─ HTML with <section>/<article> ───► DOM-aware chunker                │
                                                                       │
└── Is it FREE-FORM prose? ──────────────────────────────────────────┐
    │                                                                │
    ├─ Short (≤500 words) ──────────► No chunking. One chunk per doc.│
    │                                                                │
    ├─ Medium (500–5000 words) ────► RecursiveCharacterChunker        │
    │                              (length_function="tiktoken")      │
    │                                                                │
    ├─ Long (>5000 words) ──────────► Choose:                         │
    │   ├─ topic-coherent doc?       ────► SemanticChunker            │
    │   ├─ multi-topic w/ headings? ──► RecursiveCharacterChunker     │
    │   └─ heavy cross-references?  ────► RecursiveCharacterChunker   │
    │                                 + Anthropic contextual retrieval│
    │                                                                │
    └─ Non-English (Vi/Zh/Ja/Ko/Th/Ar) ► SentenceChunker              │
                                       (language-specific tokenizer) │
                                                                       │
└── Is your domain SPECIALISED? ──────────────────────────────────────┐
    ├─ Code corpus ────────► Voyage `voyage-code-3` + AST chunker      │
    ├─ Legal contracts ───► Voyage `voyage-law-2` + recursive (large) │
    ├─ Financial reports ─► Voyage `voyage-finance-2` + recursive     │
    └─ Multilingual ───────► BAAI/bge-m3 + sentence chunker            │
                                                                       │
                                                                       │
```

---

## 2. Parameter recommendations by chunker

### 2.1 RecursiveCharacterChunker (default)

| Document type | chunk_size (tokens) | chunk_overlap (tokens) | Notes |
| --- | ---: | ---: | --- |
| News articles | 256 | 32 | Short docs, no need for long chunks |
| Long-form articles | 512 | 64 | Standard default |
| Reports, white papers | 512 | 64 | Balanced |
| Code | 1024 | 128 | Code "sentences" are long |
| Legal contracts | 1024 | 128 | Legal context spans sentences |
| Wiki / encyclopedic | 512 | 64 | Standard |
| Conversation logs | 256 | 0 | Q+A per chunk; overlap unnecessary |
| Vietnamese / CJK | 384 | 48 | Tokens dense per char |

> Source: cross-referenced from Pinecone, Anthropic, LangChain, MS LongRAG.

### 2.2 SentenceChunker

| Document type | max_tokens | overlap_tokens | tokenizer |
| --- | ---: | ---: | --- |
| Vietnamese | 512 | 64 | `underthesea` |
| English news | 512 | 64 | `blingfire` |
| English long-form | 800 | 100 | `blingfire` or `pysbd` |
| Multilingual mix | 384 | 48 | `spacy` (multi-language) |

### 2.3 SemanticChunker

| Document type | percentile threshold | min_chunk_size | buffer_size |
| --- | ---: | ---: | ---: |
| Topic-drifting articles | 92 | 200 chars | 1 |
| Single-topic dense docs | 95 | 300 chars | 2 |
| Noisy / dialogue | 88 (lower) | 100 chars | 0 |

### 2.4 TokenChunker

| Embedder | chunk_size | overlap |
| --- | ---: | ---: |
| OpenAI text-embedding-3 | 512 | 64 |
| Voyage voyage-3 | 1024 | 128 |
| Voyage voyage-3-large | 1024 | 128 |
| Cohere embed-multilingual-v3.0 | 480 (under 512) | 60 |
| Cohere embed-v4.0 | 1024 | 128 |
| BAAI/bge-m3 | 1024 | 128 |
| Jina v3 | 1024 | 128 |
| Jina v4 | 2048 | 200 |

---

## 3. The 5 most important rules

### Rule 1 — Measure size in TOKENS, not chars

Char-based budgets misfire on:
- **Vietnamese** (diacritics → more tokens than expected)
- **Chinese, Japanese, Korean** (no spaces, very high tokens/char)
- **Code** (special chars tokenize unpredictably)
- **Math / LaTeX**

Use `length_function="tiktoken"` (or HF tokenizer of the actual embedder).

### Rule 2 — Pick chunk_size based on the EMBEDDER, not feeling

```
Effective context budget = embedder context window × 0.5
```

OpenAI 8,191 → use **≤2,048 tokens** for safety + room for overlap + headers.
BGE-M3 8,192 → same.
Cohere v3 512 → use **≤400 tokens**.
Voyage v3 32,000 → use **up to 4,096 tokens** for long chunks (but bigger
isn't always better — see Rule 5).

### Rule 3 — Overlap is 10–20% of chunk_size

The empirical Pinecone study found:

| Overlap | Retrieval NDCG@10 (avg) |
| --- | ---: |
| 0% | 0.612 |
| 5% | 0.628 |
| **10%** | **0.641** |
| **15%** | **0.645** |
| 20% | 0.644 |
| 30% | 0.638 (returns drop — over-redundant) |

Above 20% you spend embedding cost on redundant text without retrieval gain.

> Source: <https://www.pinecone.io/learn/chunking-strategies/>

### Rule 4 — Add CONTEXT to each chunk

Anthropic's **Contextual Retrieval** result:
- Plain chunks: top-20 retrieval failure rate baseline.
- Chunks with LLM-generated context prepended: **-35% failure rate**.
- Chunks + context + BM25 hybrid: **-49% failure rate**.
- Chunks + context + BM25 + rerank: **-67% failure rate**.

> Source: <https://www.anthropic.com/engineering/contextual-retrieval>

How: for each chunk, prepend a one-sentence context generated by Claude /
GPT / any LLM, e.g. `"This chunk is from {doc_title}, section {section}. {chunk_text}"`.

```python
contextualized = f"This chunk is from the 2025 10-Q quarterly report of Acme Corp, in the Risk Factors section. The chunk discusses currency hedging policy.\n\n{chunk_text}"
```

This adds ~10% to embedding cost but yields 30–50% retrieval improvement.

Jina's `late_chunking=True` and Voyage's `contextualized_embed` provide
**API-native** versions of this technique without a separate LLM call —
prefer those when available.

### Rule 5 — Smaller chunks aren't always better

Smaller chunks → more precise retrieval (less noise) BUT more chunks total
(more API calls, larger index).

Larger chunks → coarser retrieval BUT each chunk carries more context.

Empirical sweet spot for English embedders:

| Chunk size (tokens) | Retrieval NDCG@10 |
| --- | ---: |
| 128 | 0.61 |
| 256 | 0.64 |
| **512** | **0.65** (sweet spot for English) |
| 1024 | 0.63 (returns drop) |
| 2048 | 0.58 |

> Source: Pinecone evaluation on BEIR datasets.

For Cohere v3 (512 token limit), stay at 480 tokens.

For long-context embedders (Voyage 32k, Jina v4 32k, BGE-M3 8k), there's
a counter-intuitive result: **very long chunks (~4k–8k tokens) work well**
when combined with rerank — fewer but richer chunks reduce top-K noise.
This is the basis of Microsoft's **LongRAG** pattern.

> Source: <https://arxiv.org/abs/2406.15319> (LongRAG, June 2024)

---

## 4. The state of the art: Anthropic Contextual Retrieval

The pipeline Anthropic recommends:

```
1. CHUNK
   text → RecursiveCharacterTextSplitter(size=800, overlap=400 (50%!))

2. CONTEXTUALIZE (per chunk)
   For each chunk:
     prompt Claude: "Given the document below, here is a chunk. Provide a short
                    succinct context for this chunk to improve search retrieval."
     prepend the context to the chunk_text.

3. EMBED
   contextualized_chunks → Voyage / OpenAI / Cohere → vectors

4. INDEX
   - Dense index: HNSW over vectors
   - Sparse index: BM25 (rank_bm25 / Elasticsearch / Tantivy)

5. RETRIEVE (at query time)
   - Dense: top-150
   - Sparse: top-150
   - Fuse: Reciprocal Rank Fusion → top-100

6. RERANK
   - Cross-encoder (Voyage rerank-2.5 / Cohere rerank-v3.5 / bge-reranker-large)
   - top-100 → top-20

7. SYNTHESIZE
   - top-20 chunks → LLM → answer
```

Key implementation details:

- **Overlap is 50%** (much higher than the usual 10–20%). Each chunk
  duplicates half its predecessor — this protects against splits that cut
  important context.
- **Caching is critical** for cost — Anthropic uses Claude's prompt
  caching so the document body is uploaded once and reused for every
  chunk's context generation, cutting cost by ~90%.

Result on the published codebase eval:

| Pipeline | Pass@10 |
| --- | ---: |
| Plain RAG (baseline) | 87% |
| + Contextual chunks | 92% |
| + Contextual chunks + BM25 | 94% |
| + Contextual chunks + BM25 + rerank | **95%** |

---

## 5. Microsoft's LongRAG

LongRAG flips the conventional wisdom that "smaller chunks are better":

```
Conventional: 1M chunks of 256 tokens → top-20 small chunks
LongRAG:      62K chunks of 4K tokens → top-4 big chunks
```

The bigger chunks (~paragraphs to short sections) give the downstream LLM
more context per chunk, and the rerank step (essential here) handles
precision.

> Source: <https://arxiv.org/abs/2406.15319>

Use LongRAG when:
- Embedder has long context (Voyage 32k, BGE-M3 8k, Jina v4 32k).
- Downstream LLM has long context (Claude 200k, GPT-4 128k).
- Domain has dense, structured information (legal, scientific).

---

## 6. Parameter tuning workflow

```
1. Start with defaults:
     chunk_size=512 tokens (tiktoken), overlap=64, recursive char chunker.

2. Build evaluation set (100–500 questions with gold-standard chunks):
     - Hire annotators, OR
     - Have an LLM generate Q's from your corpus + mark which chunks
       contain the answer.

3. Run RAG with default chunks, compute:
     - Retrieval@10 (does the right chunk appear in top-10?)
     - MRR (mean reciprocal rank)
     - End-to-end answer correctness (LLM judge)

4. Sweep chunk_size in {256, 384, 512, 768, 1024}, hold overlap=64.
   Pick the size with highest Retrieval@10.

5. Sweep overlap in {0, 16, 32, 64, 96} at fixed chunk_size.

6. Try semantic chunker, contextual retrieval, or LongRAG variants:
     measure delta vs baseline.

7. Lock in the chunker config; only re-tune when embedder changes.
```

---

## 7. Quality vs cost trade-offs

```
        ┌────────────────────────────────────────────────────┐
        │                                                    │
   high │                                          ★ Contextual │
        │                                          + Rerank   │
        │                          ★ Contextual              │
quality │                          retrieval                 │
        │                 ★ Semantic chunking                │
        │            ★ LongRAG                                │
        │         ★ Recursive + good overlap                 │
        │     ★ Plain recursive                              │
   low  │ ★ Naive fixed-size                                 │
        │                                                    │
        └────────────────────────────────────────────────────┘
                       cost (per chunk) →
            low (free)                       high ($0.01+)
```

For most Lake4Rag users, plain recursive + good overlap is **already 90%
of the way there**. Add contextual retrieval / rerank when retrieval quality
becomes the bottleneck.

---

## 8. The "double-embed" optimization

When using semantic chunking, the per-sentence embeddings are computed
during chunking. Reuse them as the **chunk-level vectors** via mean
pooling rather than re-embedding the merged text — saves ~50% of
embedding cost at <2pt quality loss.

```python
def semantic_chunk_with_pooled_vectors(text, embedder):
    sents = sentence_tokenize(text)
    sent_vecs = np.array(embedder.embed_batch(sents))

    # ... find breakpoints ...

    chunks_text = []
    chunks_vec = []
    start = 0
    for bp in breakpoints:
        chunks_text.append(" ".join(sents[start : bp + 1]))
        chunks_vec.append(sent_vecs[start : bp + 1].mean(axis=0))
        start = bp + 1
    return chunks_text, chunks_vec
```

---

## 9. The "chunk a stitched window" trick

For very long documents where you can't fit the full doc in the embedder
context:

```
Long doc → split into "windows" of 4k tokens each →
For each window, run recursive_chunk(window) →
Concatenate per-window chunks back together.
```

This preserves boundary quality at the window level — only at the seam
between windows do you get arbitrary cuts. Use overlap between windows
(e.g. 500 tokens of overlap) so chunks straddling the seam appear in both
windows.

```python
def chunk_long_doc(doc: str, *, window_tokens: int = 4000, window_overlap: int = 500, chunker):
    enc = tiktoken.get_encoding("cl100k_base")
    ids = enc.encode(doc, disallowed_special=())
    chunks = []
    step = window_tokens - window_overlap
    for start in range(0, len(ids), step):
        window = enc.decode(ids[start : start + window_tokens])
        chunks.extend(chunker.chunk_text(window))
        if start + window_tokens >= len(ids):
            break
    return _dedup_chunks(chunks)


def _dedup_chunks(chunks: list[str], min_overlap: int = 50) -> list[str]:
    """Drop chunks that are nearly identical to a previous one (from window overlap)."""
    seen = set()
    out = []
    for c in chunks:
        key = c.strip()[:200]  # fingerprint
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out
```

---

## 10. Beware of these anti-patterns

1. **No overlap** → retrieval fails on boundary-crossing facts.
2. **chunk_size = embedder max context** → no room for headers, prompts,
   or expansion.
3. **Truncation = `START`** in Cohere/Voyage → drops the conclusion of
   your chunk; use `END`.
4. **Mixing chunk_size across one index** → retrieval scoring is biased
   toward whichever size the model was tuned for.
5. **Using semantic chunker without enforcing `max_chunk_size`** → some
   chunks will overflow the embedder context.
6. **Forgetting `input_type="document"`** at index time and `"query"` at
   search time → 4–6 MTEB point retrieval loss.
7. **Re-chunking with a different tokenizer than the index** → boundaries
   shift; full reindex needed.
8. **Mocking up gold-standard from one document and tuning on it** →
   overfitting; use a held-out set.

---

## 11. Putting it all together — Lake4Rag config example

```yaml
# pipeline.yaml
chunker:
  name: recursive
  chunk_size: 512
  chunk_overlap: 64
  length_function: tiktoken
  separators: ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
  keep_separator: true

contextualizer:                # optional, off by default
  name: anthropic
  model: claude-haiku-4-5
  prompt: |
    <document>
    {document}
    </document>
    Here is the chunk we want to situate within the whole document:
    <chunk>
    {chunk}
    </chunk>
    Please give a short succinct context to situate this chunk within
    the overall document for the purposes of improving search retrieval
    of the chunk. Answer only with the succinct context and nothing else.

embedder:
  name: voyage
  model: voyage-3
  input_type: document
  batch_size: 64

reranker:                       # optional, off by default
  name: voyage
  model: rerank-2.5
  top_n: 20
```

This is the recommended **default-good-but-not-SOTA** pipeline. Toggle
contextualizer + reranker for SOTA at 2–3× cost.

---

## 12. Studies & papers worth knowing

| Year | Title | What it teaches |
| --- | --- | --- |
| 2024-09 | Anthropic — Contextual Retrieval | LLM-generated context per chunk = 35–67% failure reduction. |
| 2024-06 | Microsoft — LongRAG | 4k token chunks + rerank > 256 token chunks. |
| 2023-12 | Greg Kamradt — Levels of Text Splitting | Five-level taxonomy: character → recursive → document-aware → semantic → agentic. |
| 2024-04 | Jina — Late Chunking | One-shot doc encoding then chunk pooling preserves context. |
| 2024-01 | Pinecone — Chunking Strategies | Empirical sweep of chunk_size × overlap on BEIR. |
| 2024-03 | Cohere — int8 / binary embeddings | Compression preserves >95% of float retrieval quality. |
| 2023-12 | Voyage AI — input_type matters | Asymmetric document/query encoders give +5pt retrieval. |

---

## 13. The Lake4Rag opinionated default

For 80% of users, this is the right starting point:

```python
from lake4rag import Pipeline
from lake4rag.chunkers.recursive import RecursiveCharacterChunker
from lake4rag.embedder.voyage import VoyageEmbedder

pipeline = Pipeline(
    chunker=RecursiveCharacterChunker(
        chunk_size=512,
        chunk_overlap=64,
        length_function="tiktoken",
    ),
    embedder=VoyageEmbedder(model="voyage-3", input_type="document"),
    # ... sinks ...
)
```

If your corpus is Vietnamese:

```python
from lake4rag.chunkers.sentence import SentenceChunker
from lake4rag.embedder.local import LocalEmbedder

pipeline = Pipeline(
    chunker=SentenceChunker(
        tokenizer="underthesea",
        max_tokens=512,
        overlap_tokens=64,
        length_function="hf:BAAI/bge-m3",
    ),
    embedder=LocalEmbedder(model="BAAI/bge-m3"),
)
```

---

## 14. Sources

- Pinecone — <https://www.pinecone.io/learn/chunking-strategies/>
- Anthropic — <https://www.anthropic.com/engineering/contextual-retrieval>
- Anthropic cookbook — <https://github.com/anthropics/claude-cookbooks/blob/main/capabilities/contextual-embeddings/guide.ipynb>
- Microsoft LongRAG — <https://arxiv.org/abs/2406.15319>
- LangChain text splitters — <https://python.langchain.com/docs/how_to/recursive_text_splitter/>
- LangChain `SemanticChunker` — <https://python.langchain.com/docs/how_to/semantic-chunker/>
- Greg Kamradt's Levels of Text Splitting — <https://github.com/FullStackRetrieval-com/RetrievalTutorials>
- Jina late chunking — <https://jina.ai/news/late-chunking-in-long-context-embedding-models/>
- Cohere int8/binary blog — <https://cohere.com/blog/int8-binary-embeddings>
- Voyage input_type — <https://docs.voyageai.com/docs/embeddings>
- MTEB leaderboard — <https://huggingface.co/spaces/mteb/leaderboard>

---

**Next**: `14-chunking-polars-implementation.md` — the **Lake4Rag secret
sauce** showing how to do recursive chunking using Polars vectorized
operations for 5–10× speedup over Python loops.
