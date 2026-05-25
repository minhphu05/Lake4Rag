# Kiến trúc Medallion trong Lake4Rag

```mermaid
flowchart LR
    SRC[File nguồn] --> BR[(Bronze<br/>tài liệu thô)]
    BR --> SL[(Silver<br/>chunks đã clean)]
    SL --> GD[(Gold<br/>chunks + embeddings)]
    GD -- CDF --> SK[Sinks<br/>vector DBs]
```

Mẫu thiết kế Medallion (Bronze / Silver / Gold) được phổ biến bởi Databricks và giờ đã trở thành chuẩn trong data engineering hiện đại. Lake4Rag áp dụng nguyên xi, với một twist: **bảng Gold là Source of Truth cho mọi vector database downstream**.

## Tại sao 3 lớp?

Mỗi lớp trả lời một câu hỏi khác nhau và có một *hạt nhân* (rows tượng trưng cho cái gì) khác nhau.

| Lớp | Hạt nhân | Câu hỏi nó trả lời |
|---|---|---|
| Bronze | một tài liệu | "Chúng ta đã ingest cái gì, vào lúc nào?" |
| Silver | một chunk | "Chunk nào sắp được embed?" |
| Gold | một chunk đã embed | "Vector DB nên có gì lúc này?" |

Sự tách biệt này khiến incremental sync trở nên *rẻ tiền*:

- Một thay đổi ở doc đụng vào 1 Bronze row -> vài Silver rows -> vài Gold rows -> vài sink upserts.
- Đổi embedding model ghi đè Gold nhưng **không động vào Silver**.
- Đổi sink là thay đổi config; không có gì trong Bronze / Silver / Gold di chuyển.

## Bronze

Schema (Polars):

```python
{
    "doc_id":       Utf8,
    "source_uri":   Utf8,
    "raw_text":     Utf8,
    "content_hash": Utf8,                         # sha256 của text đã normalize
    "ingested_at":  Datetime("us", "UTC"),
    "parser_name":  Utf8,
    "metadata":     Utf8,                          # JSON-encoded
}
```

Ingestor + Parser sinh ra bảng này. Chúng ta dedupe rows bằng `(doc_id, content_hash)` nên re-crawl không bao giờ ghi đè file không thay đổi.

## Silver

Schema:

```python
{
    "chunk_id":         Utf8,                     # f"{doc_id}::{idx:06d}"
    "doc_id":           Utf8,
    "chunk_index":      UInt32,
    "text":             Utf8,
    "token_count":      UInt32,
    "char_count":       UInt32,
    "content_hash":     Utf8,                      # sha256 của text chunk
    "source_doc_hash":  Utf8,                      # hash của Bronze cha
    "processed_at":     Datetime("us", "UTC"),
    "processor_name":   Utf8,
    "metadata":         Utf8,
}
```

Processor sinh Silver. `source_doc_hash` cực kỳ quan trọng: khi `content_hash` của một Bronze row thay đổi, bước cascade-delete xóa các Silver rows mà `source_doc_hash` không còn khớp với Bronze hash hiện tại của `doc_id` đó. Cái xóa này rồi propagate event xuống Gold rồi xuống các sinks.

## Gold

Schema:

```python
{
    "chunk_id":      Utf8,
    "doc_id":        Utf8,
    "text":          Utf8,
    "vector":        List(Float32),
    "vector_dim":    UInt32,
    "model":         Utf8,
    "content_hash":  Utf8,
    "embedded_at":   Datetime("us", "UTC"),
    "metadata":      Utf8,
}
```

Embedder bỏ qua các chunks mà `(chunk_id, content_hash)` đã có trong Gold, nên re-embed chỉ xảy ra khi chunk thực sự đổi.

Gold bật **Change Data Feed (CDF)**. Syncer đọc CDF từ checkpoint của sink trước rồi phát ra upsert / delete tương ứng cho mỗi vector DB downstream.

## Tại sao Delta Lake (không phải Parquet thuần)?

Parquet thuần là immutable: mỗi thay đổi ghi đè cả file. Delta Lake thêm:

- Transaction log (`_delta_log/`) per bảng -> ACID ngay trên object stores.
- `MERGE INTO` native -> upsert idempotent rẻ tiền.
- Time-travel -> `SELECT ... VERSION AS OF 7` là một query thực thụ.
- CDF -> luồng diff per-row, secret sauce của incremental sync.

Lake4Rag dùng [`delta-rs`](https://github.com/delta-io/delta-rs) (implementation Rust) nên không có JVM. `pip install lake4rag` là tất cả những gì bạn cần.

## Tại sao 3 lớp này, không phải 5?

Một biến thể phổ biến thêm "Platinum" (business-aggregate) và "Raw" (pre-Bronze landing zone). Chúng ta cố ý giữ ở 3 vì:

- Raw = data lake hiện có / blob store của bạn. Lake4Rag không cần copy vào.
- Platinum aggregates không thuộc phạm vi corpus RAG — embedded chunk *là* artefact mà người dùng cuối nhìn thấy.

Nếu bạn thực sự muốn thêm lớp, chỉ cần trỏ pipeline Lake4Rag khác vào bảng Gold của chúng ta như nguồn Bronze của nó. Framework có tính composable.
