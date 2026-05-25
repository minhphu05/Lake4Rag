# 11 — Semantic Chunking

> **TL;DR for Lake4Rag**: Semantic chunking finds **natural topic
> boundaries** by computing per-sentence embeddings and splitting where
> consecutive sentences are semantically dissimilar. Pioneered by Greg
> Kamradt and popularised by LangChain's `SemanticChunker`, it produces
> the most semantically coherent chunks of any non-LLM method, but
> introduces a **chicken-and-egg** problem: you must call the embedder
> *during* chunking, before the main embedding pipeline runs. In
> Lake4Rag we expose it via `SemanticChunker` but recommend it only when
> retrieval quality at the long-tail of documents matters more than
> indexing throughput.

**LangChain `SemanticChunker`**: <https://python.langchain.com/docs/how_to/semantic-chunker/>
**Greg Kamradt's original notebook**: <https://github.com/FullStackRetrieval-com/RetrievalTutorials/blob/main/tutorials/LevelsOfTextSplitting/5_Levels_Of_Text_Splitting.ipynb>

---

## 1. The intuition

Sentence-level fixed chunking is bad when adjacent sentences talk about
unrelated things. Example:

```
S1: "Our Q3 revenue increased 18%."
S2: "Specifically, EMEA grew 22%."
S3: "EMEA's growth was driven by new product launches."

S4: "Separately, our R&D pipeline now has 12 new programs."
S5: "Three are in Phase III trials."
```

A character/token chunker might split anywhere — possibly between S3 and
S4 (good) or between S2 and S3 (bad). Semantic chunking computes the
**cosine distance** between consecutive sentence embeddings, and splits at
the **peaks**:

```
            Sentence index:  1 → 2 → 3 → 4 → 5
Cosine distance to prev:        0.12  0.08  0.71  0.18
                                       ^^^^^ split here
```

The big jump 3→4 indicates a topic boundary.

---

## 2. The standard algorithm (Kamradt / LangChain)

```
def semantic_chunk(text, embeddings, threshold_pct=95):
    # 1) Sentence-tokenize the doc
    sents = sentence_tokenize(text)

    # 2) Embed each sentence (this is the expensive step!)
    vecs = embeddings.embed_documents(sents)

    # 3) Compute distance between consecutive sentence embeddings
    dists = [1 - cosine(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]

    # 4) Find breakpoints at the Pth percentile of those distances
    cutoff = percentile(dists, threshold_pct)
    breakpoints = [i for i, d in enumerate(dists) if d > cutoff]

    # 5) Group sentences between breakpoints into chunks
    chunks = []
    start = 0
    for bp in breakpoints:
        chunks.append(" ".join(sents[start : bp + 1]))
        start = bp + 1
    if start < len(sents):
        chunks.append(" ".join(sents[start:]))

    return chunks
```

### 2.1 Threshold strategies

LangChain's `SemanticChunker` ships with four `breakpoint_threshold_type`s:

| Type | What it does | When to use |
| --- | --- | --- |
| `percentile` (default) | Split at top-K% distances | Most prose |
| `standard_deviation` | Split at `mean + k * std` | Documents with consistent topic flow |
| `interquartile` | Split at `Q3 + 1.5 * IQR` | Noisy / outlier-heavy text |
| `gradient` | Split where the **derivative** of cosine distance peaks | Long technical documents |

Default percentile is **95**: top 5% of distance values become breakpoints.
Lower percentile (90 or 85) → more, smaller chunks. Higher (97) → fewer,
larger chunks.

---

## 3. Working LangChain example

```bash
pip install -U langchain-experimental langchain-openai sentence-transformers
```

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

emb = OpenAIEmbeddings(model="text-embedding-3-small")

splitter = SemanticChunker(
    emb,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95,
    # Optional: minimum chunk size to enforce
    # number_of_chunks=None,
    # min_chunk_size=200,
)

doc = """
Q3 revenue increased 18% year-over-year. EMEA growth was the standout, up 22% on new product launches. Our top three SKUs together accounted for 41% of revenue.

Separately, the R&D pipeline added 12 new programs this quarter. Three are now in Phase III trials. The Phase III readouts are expected in Q1 next year.

Looking ahead, we expect Q4 to be more muted due to FX headwinds.
"""

chunks = splitter.split_text(doc)
for i, c in enumerate(chunks):
    print(f"--- chunk {i} ({len(c)} chars) ---")
    print(c)
```

Likely output (depends on threshold):

```
--- chunk 0 ---
Q3 revenue increased 18% year-over-year. EMEA growth was the standout, up 22% on new product launches. Our top three SKUs together accounted for 41% of revenue.

--- chunk 1 ---
Separately, the R&D pipeline added 12 new programs this quarter. Three are now in Phase III trials. The Phase III readouts are expected in Q1 next year.

--- chunk 2 ---
Looking ahead, we expect Q4 to be more muted due to FX headwinds.
```

Three topic-coherent chunks, no mid-sentence splits, no awkward boundaries.

---

## 4. From-scratch implementation (no LangChain)

```python
from __future__ import annotations
import numpy as np
from typing import Iterable
from sklearn.metrics.pairwise import cosine_similarity


def _sentence_tokenize(text: str) -> list[str]:
    """Very basic English sentence splitter. Replace with spaCy/NLTK for production."""
    import re
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def semantic_chunk(
    text: str,
    embedder,
    *,
    breakpoint_threshold_type: str = "percentile",
    breakpoint_threshold_amount: float = 95,
    buffer_size: int = 1,
    min_chunk_size: int = 100,
) -> list[str]:
    """Pure-NumPy semantic chunker.

    Args:
        text: Input document.
        embedder: An object with `.embed_batch(list[str]) -> list[list[float]]`.
        breakpoint_threshold_type: "percentile" / "standard_deviation" / "interquartile" / "gradient".
        breakpoint_threshold_amount: meaning depends on type:
            percentile -> 0–100, e.g. 95
            standard_deviation -> e.g. 3 (means mean+3σ)
            interquartile -> e.g. 1.5 (Q3 + 1.5*IQR)
            gradient -> e.g. 95 (top-K% derivative)
        buffer_size: Sentences to include on each side when embedding for context.
        min_chunk_size: Re-merge chunks smaller than this many characters.
    """
    sents = _sentence_tokenize(text)
    if len(sents) <= 1:
        return sents

    # 1) Embed sentences with surrounding context (buffer)
    contexts = []
    for i, s in enumerate(sents):
        start = max(0, i - buffer_size)
        end = min(len(sents), i + buffer_size + 1)
        contexts.append(" ".join(sents[start:end]))
    vecs = np.array(embedder.embed_batch(contexts), dtype=np.float32)

    # 2) Cosine distances between consecutive sentences
    sims = cosine_similarity(vecs[:-1], vecs[1:]).diagonal()
    dists = 1.0 - sims

    # 3) Pick breakpoints by strategy
    if breakpoint_threshold_type == "percentile":
        cutoff = float(np.percentile(dists, breakpoint_threshold_amount))
    elif breakpoint_threshold_type == "standard_deviation":
        cutoff = float(dists.mean() + breakpoint_threshold_amount * dists.std())
    elif breakpoint_threshold_type == "interquartile":
        q1, q3 = np.percentile(dists, [25, 75])
        cutoff = float(q3 + breakpoint_threshold_amount * (q3 - q1))
    elif breakpoint_threshold_type == "gradient":
        diffs = np.abs(np.diff(dists))
        grad_cutoff = float(np.percentile(diffs, breakpoint_threshold_amount))
        breakpoints = [i for i, d in enumerate(diffs) if d > grad_cutoff]
        return _group_by_breakpoints(sents, breakpoints, min_chunk_size)
    else:
        raise ValueError(f"Unknown breakpoint_threshold_type: {breakpoint_threshold_type!r}")

    breakpoints = [i for i, d in enumerate(dists) if d > cutoff]
    return _group_by_breakpoints(sents, breakpoints, min_chunk_size)


def _group_by_breakpoints(sents: list[str], breakpoints: list[int], min_size: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    for bp in breakpoints:
        joined = " ".join(sents[start : bp + 1])
        chunks.append(joined)
        start = bp + 1
    if start < len(sents):
        chunks.append(" ".join(sents[start:]))

    # Re-merge tiny tail chunks
    merged: list[str] = []
    for c in chunks:
        if merged and len(merged[-1]) < min_size:
            merged[-1] = merged[-1] + " " + c
        else:
            merged.append(c)
    return merged
```

### 4.1 Plugging Lake4Rag's `BaseEmbedder` in

```python
from lake4rag.embedder.registry import get_embedder

emb = get_embedder("local", model="BAAI/bge-m3")
chunks = semantic_chunk(my_doc, embedder=emb, breakpoint_threshold_amount=92)
```

Because `BaseEmbedder.embed_batch` is the same interface as the LangChain
`Embeddings` protocol, you can pass **any Lake4Rag embedder** to the
semantic chunker.

---

## 5. The chicken-and-egg problem

```
┌─────────────────────────────────────────────────────────────┐
│  Lake4Rag pipeline (oversimplified):                        │
│                                                             │
│   Bronze (raw text)                                         │
│      │                                                      │
│      ▼                                                      │
│   ┌──────────────────────────────────────────────┐          │
│   │  Chunker                                     │          │
│   │   - semantic chunker calls embedder INSIDE  ←┼─── ⚠️    │
│   └──────────────────────────────────────────────┘          │
│      │                                                      │
│      ▼                                                      │
│   Silver (chunks)                                           │
│      │                                                      │
│      ▼                                                      │
│   Embedder (calls embedder AGAIN on full chunks)            │
│      │                                                      │
│      ▼                                                      │
│   Gold (vectors)                                            │
└─────────────────────────────────────────────────────────────┘
```

**Embedding cost is doubled.** Worse, the sentence-level embeddings are
*throwaway* — Lake4Rag's Silver schema only stores chunk-level embeddings.

### 5.1 Mitigation: reuse sentence embeddings

Smart pipelines reuse the sentence-level embeddings as **chunk embeddings**
by averaging (mean-pooling) all sentence vectors in each chunk:

```python
def semantic_chunk_and_embed(text, embedder, **kw):
    sents = _sentence_tokenize(text)
    vecs = np.array(embedder.embed_batch(sents), dtype=np.float32)
    # ... same algorithm to find breakpoints ...
    chunks = []
    chunk_vecs = []
    start = 0
    for bp in breakpoints:
        chunks.append(" ".join(sents[start : bp + 1]))
        chunk_vecs.append(vecs[start : bp + 1].mean(axis=0))
        start = bp + 1
    # ...
    return chunks, chunk_vecs
```

This **avoids the double-embed**, but the chunk vector is a mean of
sentence vectors rather than a single forward pass over the full chunk
text — the embedder's [CLS] token would otherwise carry context across
sentences. Quality is ~1–2 points lower than re-embedding.

### 5.2 Mitigation: cheap small model for chunking

Use a tiny model (`all-MiniLM-L6-v2`, 23 MB, 384 dim) **only** for
sentence-level chunking decisions, then use the production embedder
(Voyage / BGE-M3) for the final chunk vectors. The MiniLM cost is
negligible (~$0.001/M sentences locally).

```python
chunker_emb = get_embedder("local", model="sentence-transformers/all-MiniLM-L6-v2")
final_emb = get_embedder("voyage", model="voyage-3")

# Use cheap embedder for chunking decisions:
chunks = semantic_chunk(doc, embedder=chunker_emb)

# Use real embedder for final chunk embeddings:
vectors = final_emb.embed_batch(chunks)
```

---

## 6. Performance considerations

For a typical 5,000-word document:
- ~250 sentences
- 250 sentence embeddings = 1 API call to OpenAI ≈ 0.4s + $0.0001
- Plus N chunk embeddings = another API call
- **Total: ~2× the time and cost of recursive chunking.**

For Lake4Rag at 1M+ doc scale, recursive character chunking takes ~10
min; semantic chunking takes ~3 hours and costs ~$200 extra.

**Recommendation**: enable semantic chunking selectively for high-value
documents (legal opinions, scientific papers, long-form journalism) and
use recursive character for the long tail.

---

## 7. Lake4Rag `SemanticChunker` sketch

```python
# src/lake4rag/chunkers/semantic.py
from __future__ import annotations
from typing import Any

import numpy as np

from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.registry import register_chunker


@register_chunker("semantic")
class SemanticChunker(BaseChunker):
    name = "semantic"

    def __init__(
        self,
        *,
        embedder: Any,  # any BaseEmbedder
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 95,
        buffer_size: int = 1,
        min_chunk_size: int = 100,
        sentence_tokenizer: str = "regex",
        max_chunk_size: int | None = None,
    ) -> None:
        if breakpoint_threshold_type not in {"percentile", "standard_deviation", "interquartile", "gradient"}:
            raise ValueError(f"Unknown threshold type: {breakpoint_threshold_type}")
        self.embedder = embedder
        self.breakpoint_threshold_type = breakpoint_threshold_type
        self.breakpoint_threshold_amount = breakpoint_threshold_amount
        self.buffer_size = buffer_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.sentence_tokenizer = sentence_tokenizer

    def chunk_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        sents = self._tokenize_sentences(text)
        if len(sents) <= 1:
            return sents
        return self._chunk(sents)

    def _tokenize_sentences(self, text: str) -> list[str]:
        if self.sentence_tokenizer == "regex":
            import re
            return [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", text.strip()) if s.strip()]
        if self.sentence_tokenizer == "spacy":
            from spacy.lang.en import English
            nlp = English()
            nlp.add_pipe("sentencizer")
            return [s.text.strip() for s in nlp(text).sents if s.text.strip()]
        if self.sentence_tokenizer == "underthesea":
            from underthesea import sent_tokenize
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        if self.sentence_tokenizer == "blingfire":
            import blingfire
            return blingfire.text_to_sentences(text).split("\n")
        raise ValueError(f"Unknown sentence_tokenizer: {self.sentence_tokenizer}")

    def _chunk(self, sents: list[str]) -> list[str]:
        contexts = []
        for i in range(len(sents)):
            start = max(0, i - self.buffer_size)
            end = min(len(sents), i + self.buffer_size + 1)
            contexts.append(" ".join(sents[start:end]))
        vecs = np.array(self.embedder.embed_batch(contexts), dtype=np.float32)
        # Cosine similarity (vectors must be normalized; many embedders default to normalized)
        sims = np.array([
            float(np.dot(vecs[i], vecs[i + 1]))
            for i in range(len(vecs) - 1)
        ])
        dists = 1.0 - sims

        bps = self._breakpoints(dists)
        chunks = []
        start = 0
        for bp in bps:
            chunks.append(" ".join(sents[start : bp + 1]))
            start = bp + 1
        if start < len(sents):
            chunks.append(" ".join(sents[start:]))

        # Optional max_chunk_size: hard split anything bigger.
        if self.max_chunk_size is not None:
            chunks = self._enforce_max(chunks)

        # Re-merge tiny chunks
        merged = []
        for c in chunks:
            if merged and len(merged[-1]) < self.min_chunk_size:
                merged[-1] = merged[-1] + " " + c
            else:
                merged.append(c)
        return merged

    def _breakpoints(self, dists: np.ndarray) -> list[int]:
        t = self.breakpoint_threshold_type
        amt = self.breakpoint_threshold_amount
        if t == "percentile":
            cutoff = float(np.percentile(dists, amt))
        elif t == "standard_deviation":
            cutoff = float(dists.mean() + amt * dists.std())
        elif t == "interquartile":
            q1, q3 = np.percentile(dists, [25, 75])
            cutoff = float(q3 + amt * (q3 - q1))
        elif t == "gradient":
            diffs = np.abs(np.diff(dists))
            cutoff = float(np.percentile(diffs, amt))
            return [i for i, d in enumerate(diffs) if d > cutoff]
        return [i for i, d in enumerate(dists) if d > cutoff]

    def _enforce_max(self, chunks: list[str]) -> list[str]:
        out = []
        for c in chunks:
            if len(c) <= self.max_chunk_size:
                out.append(c)
                continue
            # Hard char-level fallback for over-size chunks
            for i in range(0, len(c), self.max_chunk_size):
                out.append(c[i : i + self.max_chunk_size])
        return out
```

---

## 8. Pros

✅ Maximally semantically coherent chunks.
✅ Chunks vary in size to match natural topic units.
✅ Better retrieval on topic-drifting documents (legal opinions, long
   articles, research papers).
✅ Composable with other chunkers (use as a second pass refinement).

---

## 9. Cons

❌ Chicken-and-egg: requires the embedder at chunk-time.
❌ Slower and more expensive than character/token chunking.
❌ Threshold tuning is empirical (percentile is dataset-dependent).
❌ Chunk size is unbounded → may exceed embedder context.
   (Mitigate with `max_chunk_size` post-pass.)
❌ Quality gains are modest (~1–3 points NDCG@10) vs. recursive on most
   benchmarks (Pinecone, RAGAS).
❌ Non-deterministic across embedder versions.

---

## 10. When to use semantic chunking

Use it when:
- Documents are long (>2,000 words) and topic-drifting.
- Retrieval quality on the long tail matters more than indexing cost.
- You have access to a cheap local sentence-level embedder.
- Domain: legal opinions, academic papers, long-form journalism, novels.

Skip it when:
- Documents are short (<500 words) — recursive is enough.
- Indexing throughput / cost matter more than 1–3 point retrieval gains.
- Documents are highly structured (Markdown headers, code) — use
  structural chunkers instead.

---

## 11. Combining with Anthropic's contextual retrieval

The strongest published pipeline for RAG retrieval in 2025–2026 combines:

1. **Sentence-tokenize** the doc.
2. **Semantic-chunk** at percentile=92.
3. **Prepend per-chunk context** generated by a cheap LLM (Anthropic's
   contextual retrieval). E.g. `"This chunk is from {doc_title}, section
   {section}. {chunk_text}"`.
4. **Embed** with a strong embedder (Voyage `voyage-3-large` or Cohere
   `embed-v4.0`).
5. **Hybrid retrieve** with dense vectors + BM25.
6. **Rerank** top-50 with cross-encoder.

This stack achieves the SOTA Pass@10 on the FactScore benchmark.

See `13-chunking-best-practices.md` for the full breakdown.

---

## 12. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| Naïve regex sentence split on Vietnamese | Use `underthesea.sent_tokenize` (see `12-chunking-sentence.md`). |
| Embedder returns unnormalized vectors | Normalize before computing cosine; `sentence-transformers` has `normalize_embeddings=True`. |
| Percentile too high → 1 mega-chunk | Lower threshold (e.g. 90) or pair with `max_chunk_size`. |
| Percentile too low → too many tiny chunks | Raise threshold (95–97) or enforce `min_chunk_size`. |
| Unbounded `max_chunk_size` → API 400 errors | Always set `max_chunk_size` ≤ embedder context. |
| Different chunk boundaries each run | Pin embedder version + threshold; results aren't perfectly reproducible across embedder upgrades. |

---

## 13. Sources

- LangChain `SemanticChunker` — <https://python.langchain.com/docs/how_to/semantic-chunker/>
- LangChain experimental source — <https://github.com/langchain-ai/langchain/blob/master/libs/experimental/langchain_experimental/text_splitter.py>
- Greg Kamradt's "5 Levels of Text Splitting" tutorial — <https://github.com/FullStackRetrieval-com/RetrievalTutorials/blob/main/tutorials/LevelsOfTextSplitting/5_Levels_Of_Text_Splitting.ipynb>
- Pinecone semantic chunking blog — <https://www.pinecone.io/learn/chunking-strategies/>
- Anthropic Contextual Retrieval — <https://www.anthropic.com/engineering/contextual-retrieval>

---

**Next**: `12-chunking-sentence.md` for sentence-grouping chunkers
(including Vietnamese-specific tokenization), and
`13-chunking-best-practices.md` for the decision tree.
