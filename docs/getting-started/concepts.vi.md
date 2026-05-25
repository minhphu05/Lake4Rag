# Khái niệm cốt lõi

Một tour ngắn về các ý tưởng nền tảng của Lake4Rag.

## 1. Tách biệt Compute và Storage

Lake4Rag là **compute engine**. Nó không bao giờ sở hữu bytes của bạn. Bạn trỏ nó tới một URI của object store, nó dựng các bảng Bronze / Silver / Gold ở đó, rồi đi.

| URI scheme | Backend |
|---|---|
| `file:///...` | Ổ đĩa local (lý tưởng cho dev). |
| `s3://...` | Amazon S3 (và S3-compatible: MinIO, Wasabi, v.v.). |
| `abfss://...` | Azure Data Lake Storage Gen2. |
| `gs://...` | Google Cloud Storage. |

Bạn có thể chuyển từ laptop sang ADLS chỉ bằng cách đổi một chuỗi URI. Code của framework giữ nguyên.

## 2. Open Table Format (Delta Lake)

Lake4Rag mặc định dùng **Delta Lake** qua `delta-rs`. So với Parquet thuần, bạn được:

- **Giao dịch ACID** ngay trên object store.
- `MERGE INTO` cho upsert rẻ tiền (nền tảng của incremental sync).
- **Time-travel** — query corpus như nó tồn tại hôm qua, tuần trước, trước khi sửa điều khoản 4.
- **Change Data Feed (CDF)** — luồng diff per-row mà Lake4Rag's Syncer đọc thay vì full re-scan.

Không JVM, không Spark cluster, không ZooKeeper. Pure Rust ở dưới, Python ở trên.

## 3. Kiến trúc Medallion

```
Bronze ------------> Silver ------------> Gold ------------> Sinks
(tài liệu thô)    (chunks đã clean)    (chunks + embed)    (vector DB)
```

| Lớp | Hạt nhân (mỗi row là gì) | Tại sao tồn tại |
|---|---|---|
| **Bronze** | một tài liệu | "Chúng ta đã ingest cái gì?" — audit trail. |
| **Silver** | một chunk | "Chunk nào sắp được embed?" — đơn vị retrieval. |
| **Gold** | một chunk đã embed | "Vector DB nên có gì lúc này?" — Source of Truth cho sinks. |

Mỗi lớp là một bảng Delta đúng nghĩa. Bạn có thể query chúng với DuckDB, Polars, Spark, Trino, BigQuery — bất cứ thứ gì team bạn dùng.

## 4. Stateful RAG (incremental sync)

Một lần sync bình thường của Lake4Rag trông như sau:

```
1. Discover input files.
2. Hash content của từng file; so sánh với Bronze hiện có.
3. MERGE chỉ những docs mới / đã thay đổi vào Bronze.
4. Re-chunk chỉ những Bronze rows đã thay đổi vào Silver.
5. Embed chỉ những Silver chunks chưa có trong Gold.
6. Đọc Change Data Feed của Gold từ lần sync trước.
7. Upsert / delete những rows tương ứng ở mỗi sink downstream.
```

Kết quả: chạy lại pipeline trên một corpus không đổi gần như là no-op. Thêm một file thực hiện một embedding call, không phải mười ngàn.

## 5. BYOP — Bring Your Own Parser

Parse PDF / DOCX / hóa đơn scan là một bãi lầy. Lake4Rag từ chối chìm trong đó.

Kế thừa `BaseParser`, trả về một DataFrame 3 cột (`doc_id`, `raw_text`, `metadata`), cắm vào pipeline. Framework không yêu cầu thêm gì.

```python
from lake4rag.parsers import BaseParser
import polars as pl

class MyParser(BaseParser):
    name = "my_parser"
    def parse(self, file_path):
        text = ...  # dùng bất kỳ thư viện nào bạn muốn
        return pl.DataFrame(
            {"doc_id": [file_path], "raw_text": [text], "metadata": [self._encode_meta({})]},
            schema=self.OUTPUT_SCHEMA,
        )

pipeline.with_parser(MyParser())
```

Đó là toàn bộ contract. Xem [BYOP guide](../guides/custom-parser.md) để có ví dụ chi tiết.

## 6. Sinks pluggable + NativeLakeSink

Bảng Gold là **Source of Truth**. Sinks là materialised views thay thế được. Muốn migrate từ MongoDB sang pgvector? Cấu hình sink mới, chạy sync, xong — không cần re-embed.

Bạn cũng có thể subscribe **nhiều** sinks vào cùng bảng Gold. Mỗi sink có watermark riêng nên chúng tiến độ độc lập.

**Đặc biệt**: `NativeLakeSink` cho phép vector search **trực tiếp trên Delta table** không cần external DB — dùng NumPy SIMD brute-force (< 1M vectors) hoặc USearch HNSW (ở quy mô tỉ vector). Tiết kiệm $5,000/tháng tiền Pinecone.

## 7. Không JVM, không Spark, không bất ngờ

Mọi thứ ship dưới dạng Python wheel bình thường và chạy mượt trên:

- Laptop của bạn.
- VM cloud 2 GB.
- Lambda / Cloud Function (cold-start friendly).
- Notebook Databricks.
- Kubernetes cron job.

Lake4Rag cố ý tránh các dependency trói framework vào một runtime cụ thể.
