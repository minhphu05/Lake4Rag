# Lake4Rag

<p align="center">
  <img src="../assets/lake4rag-logo.png" alt="Lake4Rag" width="280"/>
</p>

> **Lake4Rag là framework data pipeline cho RAG hiệu năng cao và stateful, sử dụng Polars + delta-rs trên kiến trúc Medallion.**

Lake4Rag biến một object store thuần (ADLS, S3, GCS, MinIO, hoặc ổ cứng laptop) thành một pipeline xử lý dữ liệu **stateful, có versioning, đồng bộ incremental** cho Retrieval-Augmented Generation — không cần Spark, không JVM, không runtime nặng nề nào.

## Trong 1 phút

```python
from lake4rag import RAGPipeline, PolarsProcessor
from lake4rag.embedder import VoyageEmbedder
from lake4rag.sinks import MongoVectorSink

pipeline = (
    RAGPipeline(storage_uri="abfss://rag-lake@myaccount.dfs.core.windows.net/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
    .with_embedder(VoyageEmbedder(model="voyage-2", batch_size=128))
    .with_sink(MongoVectorSink(connection_string="mongodb+srv://...", database="rag", collection="legal_docs"))
)

pipeline.run_incremental_sync(source="raw_crawled_data/")
```

Lần chạy đầu tiên là full ingest. Mọi lần chạy sau đó chỉ xử lý phần đã thay đổi.

## Tại sao?

Phần lớn các "RAG framework" dừng ở mức *"gọi API embedding rồi nhét vector vào database"*. Cách đó hoạt động cho demo 10 trang. Nó sụp đổ ở quy mô doanh nghiệp khi:

- Tài liệu thay đổi. Có cái bị xóa. Có cái được crawl lại.
- Bạn cần audit trail — phiên bản nào của luật / hợp đồng / chính sách đã sinh ra câu trả lời này?
- Bạn không thể chờ Spark cluster start trong 30 phút chỉ để ingest 200 file PDF.
- Bạn không muốn bị khoá vào một vector database duy nhất mãi mãi.

Lake4Rag coi corpus RAG của bạn là một **data product có versioning** nằm trên một lakehouse thực thụ, không phải là một ETL script chạy 1 lần.

## Kiến trúc bên trong

```mermaid
flowchart LR
    subgraph "Compute (Lake4Rag)"
        I[Ingestor] --> P[Parser BYOP]
        P --> C[Polars Processor]
        C --> E[Embedder]
    end
    subgraph "Storage (Delta Lake)"
        B[(Bronze)]
        S[(Silver)]
        G[(Gold)]
    end
    subgraph "Sinks"
        NL[NativeLake]
        PG[pgvector]
        M[MongoDB]
        Q[Qdrant]
    end
    I --> B
    C --> S
    E --> G
    G -- CDF --> NL
    G -- CDF --> PG
    G -- CDF --> M
    G -- CDF --> Q
```

- **Polars + delta-rs** ở dưới: Rust-to-Rust, Arrow zero-copy, không JVM.
- **Bảng Bronze / Silver / Gold** Medallion trên Delta Lake.
- **Bring Your Own Parser** — kế thừa `BaseParser`, tích hợp `docling`, `unstructured`, AWS Textract, bất cứ thứ gì.
- **Sinks pluggable** — pgvector, MongoDB Atlas, Qdrant, Milvus, Pinecone, hoặc của riêng bạn.
- **NativeLakeSink** — vector search trực tiếp trên Delta table, không cần external DB.
- **Đồng bộ incremental** — content-hash dedup + Delta Change Data Feed.

## Đi đâu tiếp?

- Bạn mới? Bắt đầu từ [Quickstart](getting-started/quickstart.vi.md).
- Quan tâm thiết kế? Đọc [Kiến trúc Medallion](architecture/medallion.vi.md), [Stateful RAG](architecture/stateful-rag.md), và [Storage internals](architecture/storage-internals.vi.md).
- Muốn vector search không cần DB ngoài? Xem [NativeLakeSink](modules/native_lake.vi.md).
- Triển khai production? Đọc [Enterprise hardening](architecture/enterprise-hardening.vi.md) — 5 phòng thủ chí mạng.
- Tìm API? Xem [API reference](api/reference.md).

## Giấy phép

Apache License 2.0 — thân thiện với doanh nghiệp, có patent grant rõ ràng. Xem file [LICENSE](https://github.com/lake4rag/lake4rag/blob/main/LICENSE) trong repo.
