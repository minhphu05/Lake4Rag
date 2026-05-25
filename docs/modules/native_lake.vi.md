# NativeLakeSink: Vector Search trực tiếp trên Delta table

> *"Vector DB của bạn là một cache. Bảng Delta của bạn mới là sự thật."*
>
> **`NativeLakeSink` xóa bỏ cái cache đó.**

Tính năng đỉnh nhất của Lake4Rag: biến bảng Gold Delta của bạn thành một vector store query được ngay — **không cần external vector database**. File Parquet trên S3 / ADLS / ổ đĩa laptop chính là index; search engine chạy trong process Python của bạn; Shadow Index được serialize trở lại cùng lake.

## Khi nào nên dùng?

| Bạn ... | Chọn |
|---|---|
| Đang ngân sách hạn chế, ghét trả $5,000/tháng cho managed vector DB | **NativeLakeSink** |
| Có yêu cầu data-residency / VPC nghiêm ngặt (không SaaS, không third-party DB) | **NativeLakeSink** |
| Re-evaluate embedding models hàng tháng và muốn time-travel A/B mà không cần re-upload | **NativeLakeSink** |
| Cần p99 latency dưới 100 ms trên hàng ngàn user concurrent ở quy mô tỉ vector | Một managed vector DB ([PgVectorSink](sinks.md), [QdrantSink](sinks.md), …) |
| Cần freshness real-time (sub-second) | Streaming vector DB |

## Kiến trúc Dual-Search

Hai engines nằm sau cùng một API `NativeLakeSink`. Framework tự pick một cho bạn.

| Engine | Thuật toán | Tốt cho | Extra dep |
|---|---|---|---|
| **Brute force** | NumPy SIMD dot product trên ma trận đầy đủ. **Exact** KNN. | < 1M vectors. Mặc định. | (core only) |
| **HNSW** | USearch HNSW graph, lưu cạnh Gold dưới dạng Shadow Index. **Approximate** KNN. | > 1M vectors, quy mô tỉ. | `pip install 'lake4rag[native_lake]'` |
| **Auto** | Đếm số rows Gold, pick brute force hoặc HNSW theo `auto_hnsw_threshold`. | Hành vi mặc định. | -- |

```mermaid
flowchart LR
    Q[Câu query text] --> E[Embedder]
    E --> V[Query vector]
    V --> S[NativeLakeSink]
    G[(Gold Delta<br/>+ vector col)] --> S
    S --> R{số rows}
    R -- "< 1M" --> BF[Brute force<br/>NumPy SIMD]
    R -- "≥ 1M" --> HN[HNSW<br/>USearch index]
    BF --> H[Top-k hits]
    HN --> H
```

## Sử dụng trong 30 giây

```python
from lake4rag import RAGPipeline, NativeLakeSink, RecursiveCharacterChunker
from lake4rag.embedder import VoyageEmbedder
from lake4rag.processors import PolarsProcessor

pipeline = (
    RAGPipeline(storage_uri="s3://my-company-data/medallion/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=64))
    .with_embedder(VoyageEmbedder(model="voyage-2"))
    .with_sink(NativeLakeSink(engine="auto"))   # <-- dòng phép thuật
)

pipeline.run_incremental_sync(source="raw_docs/")

# Query thẳng từ cùng pipeline. Không cần SDK thứ hai, không connection string thứ hai.
results = pipeline.search(
    query="Quy định nghỉ phép năm 2026",
    top_k=5,
    filter={"department": "HR"},        # filter trên Gold metadata
)
print(results)
```

## Shadow Index hoạt động ra sao

Khi `persist_index=True` (mặc định), mỗi sync thành công kết thúc bằng việc engine ghi state của nó vào **`<storage_uri>/_index/`** — ngay cạnh các file Parquet của Gold trong cùng bucket.

```
s3://my-company-data/medallion/
├── bronze/
│   ├── _delta_log/
│   └── *.parquet
├── silver/
│   ├── _delta_log/
│   └── *.parquet
├── gold/
│   ├── _delta_log/
│   └── *.parquet
└── _index/
    ├── brute_force_v17.npz          ← Shadow Index cho Gold version 17
    ├── manifest_brute_force.json
    ├── hnsw_v17.usearch             ← (HNSW) Shadow Index
    └── manifest_hnsw.json
```

Khi cold start (FastAPI worker reboot, pod mới, …), sink:

1. Đọc Delta version hiện tại của Gold.
2. Tìm file index khớp với version đó.
3. Nếu thấy, load thẳng vào RAM (≈ instant, không rebuild).
4. Nếu không, fit index mới từ Gold rồi persist.

Đây là cái lấp khoảng trống cold-start. Không có persistence, query đầu tiên sau khi worker restart sẽ phải full Parquet scan.

## Trade-offs (thẳng thắn)

| Pro | Con |
|---|---|
| **Chi phí infra $0** — bucket lake CHÍNH LÀ database. | **Cold start** ở query đầu tiên sau reboot (Parquet load + optional index load). |
| **Data residency.** Vectors và text không bao giờ rời VPC của bạn. | Không thiết kế cho freshness sub-second; index rebuild per-sync, không per-row. |
| **Không CDC.** Bảng Gold là source of truth; không có sync layer cần maintain. | Ở quy mô tỉ vector, bạn cần backend HNSW (USearch) cho query latency. |
| **Time-travel dễ dàng.** Mỗi Gold version có thể có Shadow Index riêng. | RAM vẫn bị bound bởi index size lúc query. |
| **Multi-tenant friendly.** Mỗi tenant có bucket prefix riêng; không shared DB. | Concurrent writers phải serialize (Delta là ACID, nhưng Shadow Index thì không). |

## So sánh chi phí

| Khía cạnh | `NativeLakeSink` | `PgVectorSink` | `PineconeSink` | `MongoVectorSink` |
|---|---|---|---|---|
| External service | không | Postgres | Pinecone (SaaS) | MongoDB Atlas |
| Chi phí infra/tháng (1B vectors) | ~$20 (S3) | ~$200 (Postgres VM) | ~$5,000 | ~$1,500 |
| Query latency (warm) | 5-50 ms (1M), 1-5 ms (HNSW) | 5-20 ms | 30-80 ms | 30-80 ms |
| Query latency (cold start) | 1-5 s (load) | < 1 s | < 1 s | < 1 s |
| ACID writes | Có (Delta) | Có | -- | -- |
| Time-travel | Có (Delta versions) | -- | -- | -- |
| Data residency | đầy đủ (bucket của bạn) | đầy đủ | tùy region Pinecone | tùy region Atlas |

## Khi NÀO KHÔNG nên dùng NativeLakeSink

Hãy thẳng thắn với bản thân:

* Bạn THỰC SỰ cần p99 < 50 ms trên hàng ngàn user concurrent -> dùng vector DB thật.
* Bạn cập nhật dữ liệu mỗi giây (social media feeds) -> per-sync index rebuild trở thành bottleneck.
* Bạn không có lakehouse / object storage gì cả -> giá trị của giải pháp này sụp đổ.

Mọi trường hợp khác — corpus enterprise, ngành regulated, use cases legal/compliance, multi-tenant SaaS — đây là thiết kế chiến thắng cùng lúc về cost, governance, và operational simplicity.
