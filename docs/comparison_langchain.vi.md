# Lake4Rag vs LangChain — So sánh trung thực

> **Vì sao có trang này?** LangChain là cái tên gần như mặc định khi
> nói về RAG bằng Python. Lake4Rag được build theo một hướng *khác hẳn*
> một cách có chủ đích, và người dùng xứng đáng được nhìn rõ trade-off.
> Trang này so sánh hai framework trên mọi khía cạnh quan trọng cho
> production RAG, sau đó kể rõ **5 ý tưởng từ LangChain mà chúng ta
> đã port** và **5 ý tưởng mà chúng ta cố ý không làm**.

## Tóm tắt nhanh

| Khía cạnh | LangChain | Lake4Rag |
|---|---|---|
| **Phạm vi** | Tất cả mọi thứ (LLM, agent, prompt, parser, vector store, retriever, chain, callback…) | Chỉ data ops — parse → chunk → embed → store → search. Không wrap LLM. |
| **Trừu tượng lưu trữ** | Interface `VectorStore`, hàng chục backend cloud. Sync stateful qua `RecordManager` (cần SQL DB phụ). | Một **lakehouse** (Delta Lake trên object storage). State *chính là* storage — không cần metastore phụ. |
| **Compute** | Vòng lặp Python từng call. Parallel qua async + threadpool. | Polars (Rust, multi-thread, vectorized) end-to-end. Zero-copy Arrow xuống `delta-rs`. |
| **JVM dependency** | Không | Không — `delta-rs` là Rust thuần. Cùng một thuộc tính, cùng cách. |
| **Incremental sync** | `RecordManager` check hash từng document và upsert. Cần một DB metadata phụ (SQLAlchemy). | Delta Change Data Feed (CDF) drive sync. Watermark nằm ngay trong object storage. Không cần DB phụ. |
| **Vector search** | Luôn dùng vector DB ngoài (Pinecone / Weaviate / Chroma / Mongo / pgvector / FAISS…) | **In-lake**: BruteForce hoặc HNSW chạy trực tiếp trên Delta. Vẫn hỗ trợ sink ngoài nếu muốn. |
| **Document loader** | 100+ loader chính chủ | `UniversalParser` cover ~25 định dạng phổ biến với optional dep + BYOP. |
| **Splitter** | 20+ splitter, có `RecursiveCharacterTextSplitter.from_language(...)`, `HTMLHeaderTextSplitter`… | 6 splitter (Fixed, Recursive, Token, Sentence, MarkdownHeader, **HTMLHeader**). `RecursiveCharacterChunker.from_language(...)` cho 25+ ngôn ngữ. BYOC pluggable. |
| **Cache embedding** | `CacheBackedEmbeddings` (key-value store file/in-memory). | `EmbeddingCache` wrapper + dedup theo `content_hash` ở Gold layer. Hai lớp, bổ sung lẫn nhau. |
| **MMR / search đa dạng** | `vector_store.max_marginal_relevance_search(...)` | `NativeLakeSink.search_mmr(...)` |
| **Parent-doc retrieval** | `ParentDocumentRetriever` | `NativeLakeSink.search_with_parent_doc(...)` |
| **Xử lý dữ liệu lỗi** | Không có sẵn. | Dead Letter Queue (DLQ) ngay trên lake + API `requeue_quarantine()`. |
| **Streaming / RAM** | Hạn chế; load tất cả vào list `Document`. | `streaming_batch_size` giữ RAM ổn định cho sync triệu document. |
| **Tối ưu storage cấp thấp** | Không phải mối quan tâm của framework. | `VectorStorageConfig` (FixedSizeList, Float16/BFloat16), Z-Ordering, tombstone-aware CDF. |
| **Runtime** | CPython | CPython, hot path tối ưu bằng Polars + `delta-rs` (Rust). Cùng môi trường target. |
| **License** | MIT | Apache 2.0 |

## 5 thứ chúng ta port từ LangChain

Tất cả landed thành API hạng-nhất của Lake4Rag. Implementation phù
hợp với triết lý Lake4Rag (vectorized bằng Polars khi có thể, native
trên lake khi tự nhiên).

### 1. Enum `Language` + factory `from_language()`

LangChain ship sẵn separator đệ quy cho ~25 ngôn ngữ. Chúng ta port
nguyên xi (Apache 2.0 → Apache 2.0) và expose:

```python
from lake4rag import Language, RecursiveCharacterChunker

chunker = RecursiveCharacterChunker.from_language(
    Language.PYTHON, chunk_size=512, chunk_overlap=64
)
```

Phần split thật sự vẫn chạy qua đường vectorized
`chunk_dataframe(...)` của Lake4Rag, nên một bảng Bronze cả triệu
record vẫn chunk nhanh như cũ.

### 2. `HTMLHeaderChunker`

`HTMLHeaderTextSplitter` của LangChain split HTML tại biên `<h1>` /
`<h2>` / `<h3>` và đính header path vào metadata. Chúng ta mirror API
và thêm breadcrumb vào metadata JSON của mỗi chunk
(`{"header_path": "Page > Section A > A.1"}`). Rất tiện cho
breadcrumb citation trong UI RAG.

```python
from lake4rag import HTMLHeaderChunker

chunker = HTMLHeaderChunker(max_depth=3, attach_header_path=True)
chunks = chunker.chunk_text(html_content)
```

Dùng BeautifulSoup khi có, fallback sang `html.parser` của stdlib khi
không có.

### 3. `EmbeddingCache` (cache wrapper)

`CacheBackedEmbeddings` của LangChain wrap embedder với key-value
store. Chúng ta làm tương tự với `EmbeddingCache`:

```python
from lake4rag.embedder import VoyageEmbedder, EmbeddingCache

cached = EmbeddingCache(
    VoyageEmbedder(model="voyage-2"),
    cache_path="./.embed_cache.jsonl",
    flush_every=100,
)
pipe.with_embedder(cached)

print(cached.cache_stats)   # CacheStats(hits=1234, misses=56)
```

Cái này **bổ sung** cho dedup theo `content_hash` ở Gold table sẵn
có. Dedup ở Gold ngăn không re-embed *các chunk đã có trên lake*.
Cache wrapper xử lý thêm trường hợp **embed query ad-hoc** — đúng
pattern khi chatbot embed cùng một câu query cả ngàn lần.

### 4. MMR (Maximal Marginal Relevance)

`max_marginal_relevance_search` của LangChain diversify retrieval.
Chúng ta thêm vào `NativeLakeSink`:

```python
hits = sink.search_mmr(
    query_embedding,
    k=5,
    fetch_k=20,         # candidate pool
    lambda_mult=0.5,    # 0.0=diversity, 1.0=relevance
    filter={"department": "HR"},
)
```

`lambda_mult=1.0` → giống y `search(...)` thường; `lambda_mult=0.0`
→ tối đa độ trải. Mặc định `0.5` là điểm cân bằng hợp lý.

### 5. Parent-doc retrieval

`ParentDocumentRetriever` của LangChain index chunk nhỏ nhưng trả về
nội dung của *parent document* — pattern *small-to-big*. Chúng ta thêm:

```python
hits = sink.search_with_parent_doc(
    query_embedding,
    k=5,
    unique=True,    # dedup theo doc_id
)
# hits.parent_text giờ chứa toàn bộ raw text Bronze cho mỗi doc.
```

Khi có wire `BaseStorage`, kết quả enrich thêm field `parent_text`
lấy từ Bronze cho mỗi row. Khi standalone thì chỉ dedup theo
`doc_id`.

## 5 thứ chúng ta cố ý không làm

LangChain có *bề mặt cực rộng*. Mấy phần dưới đây không hợp với
positioning của Lake4Rag, nên chúng ta không ship. (User luôn có
thể tự lắp lên trên — Lake4Rag là data plane, không phải application.)

### 1. Wrapper LLM (`ChatOpenAI`, `ChatAnthropic`, …)

Không phải vấn đề của chúng ta. Lake4Rag dừng ở "đưa cho tôi top-k
chunks". Cái bạn làm với chunks đó — chat completion, agentic flow,
RAG fusion — là code ứng dụng của bạn, và có nhiều thư viện tốt hơn
hẳn cho việc đó (LangChain, LlamaIndex, hoặc gọi SDK trực tiếp).

### 2. Chains / `LCEL` / pipelines-of-LLM-calls

Cùng lý do. Chúng ta không model "một LLM call" như primitive. Khi
đã có chunks, bạn gọi LLM trực tiếp.

### 3. Agents và tool-calling

Quá xa scope. Dùng AutoGen, LangGraph, function calling của OpenAI,
hoặc bất cứ thứ gì hợp use case.

### 4. Prompt template / output parser

Cũng vậy — việc của ứng dụng, không phải framework data pipeline.

### 5. SQL metastore `RecordManager`

Incremental indexing của LangChain phụ thuộc vào một bảng
`RecordManager` chạy trên SQLAlchemy để track hash từng document.
Chúng ta cân nhắc port nhưng từ chối: nó thêm một *external
dependency* (thêm một DB phải provision, monitor, backup) cho state
mà **Delta Lake đã track sẵn miễn phí**. Cột `content_hash` ở Gold
cộng với Delta CDF cho cùng semantic mà không tốn thêm metastore phụ.

## Kiến trúc khác nhau, vẽ ra cho dễ thấy

```
LangChain (RAG điển hình):              Lake4Rag:

  source files                            source files
       │                                       │
       ▼                                       ▼
   DocumentLoader                       UniversalParser (BYOP)
       │                                       │
       ▼                                       ▼
   TextSplitter                         BaseChunker  ─→ bảng Silver Delta
       │                                       │
       ▼                                       ▼
   Embeddings ─→ KV cache ngoài         BaseEmbedder + EmbeddingCache (tùy chọn)
       │                                       │
       ▼                                       ▼
   VectorStore  (Pinecone /             NativeLakeSink   HOẶC sink ngoài
   Weaviate / Chroma / …)                (Delta + HNSW)        (BYOS)
       ▲                                       ▲
       │  RecordManager (SQL DB)               │  Delta CDF + watermark
       │  track hash từng doc                  │  trên object storage
       └──────── metastore tách rời            └──── state == storage
```

## Khi nào nên chọn cái nào

| Bạn muốn… | Chọn |
|---|---|
| Agent LLM, chain, prompt template | **LangChain** (hoặc LlamaIndex) |
| Hệ sinh thái tích hợp vector store sẵn rất rộng | **LangChain** |
| Sync incremental kiểu lakehouse cho hàng triệu document | **Lake4Rag** |
| Bỏ luôn vector DB ngoài ($$$), chạy search trên chính lake | **Lake4Rag** |
| ACID transaction, time travel, CDF cho corpus RAG | **Lake4Rag** (Delta) |
| Hiệu năng Polars/Arrow trên data pipeline | **Lake4Rag** |
| Chạy batch ingest RAG trên VM 2 GB không cần JVM, không cần DB phụ | **Lake4Rag** |

## Hai cái compose được với nhau

Không có gì cản bạn dùng cả hai. Pattern phổ biến:

```python
# Data plane: Lake4Rag để ingest + native search
from lake4rag import RAGPipeline, NativeLakeSink

pipe = RAGPipeline(storage_uri="s3://my-corpus/lake/")
pipe.with_sink(NativeLakeSink(engine="hnsw"))
pipe.run_incremental_sync(source=...)

# Application: LangChain cho lớp chat
chunks = pipe.search(query="...", top_k=5)
# … rồi feed chunks đó vào stack LLM bạn thích
```

Data nằm trên lake của bạn, search chạy in-process, lớp ứng dụng là
gì cũng được tùy bạn.

---

> **Nguồn & license.** Enum `Language` và list separator theo ngôn
> ngữ adapt từ
> [`langchain-text-splitters`](https://github.com/langchain-ai/langchain/tree/master/libs/text-splitters)
> (Apache License 2.0). Mô tả thuật toán MMR theo Carbonell & Goldstein
> (SIGIR 1998). Cả hai đã được credit trong source file tương ứng.
