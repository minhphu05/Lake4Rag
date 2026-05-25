# Quickstart

Trang này đưa bạn từ con số 0 đến một pipeline Lake4Rag chạy được, trong dưới năm phút.

## 1. Cài đặt

```bash
pip install lake4rag
```

(Bản cài mặc định cho bạn engine lõi cộng với in-memory sink và hash embedder, cả hai đều không cần API key.)

## 2. Bỏ vài file text vào một thư mục

```bash
mkdir -p ./my_notes
echo "Lake4Rag là framework data pipeline cho RAG hiệu năng cao." > ./my_notes/intro.txt
echo "Nó dùng Polars + delta-rs cho pipeline Rust-to-Rust." > ./my_notes/engine.txt
```

## 3. Chạy một pipeline

```python
from lake4rag import RAGPipeline
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.embedder import MockEmbedder
from lake4rag.sinks import InMemorySink

sink = InMemorySink()

pipeline = (
    RAGPipeline(storage_uri="file:///tmp/lake4rag-demo")
    .with_parser(SimpleTextParser())
    .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
    .with_embedder(MockEmbedder(dim=64))
    .with_sink(sink)
)

report = pipeline.run_incremental_sync(source="./my_notes/")
print(report)

# Tìm kiếm qua sink vừa được điền dữ liệu:
embedder = MockEmbedder(dim=64)
[query] = embedder.embed_batch(["Lake4Rag là gì?"])
print(sink.search(query, k=2))
```

Bạn sẽ thấy output kiểu như:

```text
SyncReport(discovered=2, bronze_upserts=2, silver_chunks=2, embedded=2,
           sink_upserts=2, sink_deletes=0, duration=0.04s, errors=0)
```

## 4. Vừa rồi đã xảy ra gì?

Lake4Rag tạo ra cấu trúc sau trên ổ đĩa:

```
/tmp/lake4rag-demo/
├── bronze/
│   ├── _delta_log/
│   └── *.parquet
├── silver/
│   ├── _delta_log/
│   └── *.parquet
├── gold/
│   ├── _delta_log/
│   └── *.parquet
└── _checkpoints/
    └── sink_inmemory.json
```

- **Bronze** — text thô + content hash cho từng file.
- **Silver** — text đã làm sạch và chunked.
- **Gold** — chunks kèm embeddings (Source of Truth).
- **`_checkpoints/`** — watermark per-sink để lần chạy tiếp theo chỉ xử lý phần đã thay đổi.

## 5. Sửa nội dung, chạy lại

```bash
echo "Và nó được phát hành dưới giấy phép Apache 2.0." >> ./my_notes/intro.txt
```

```python
report = pipeline.run_incremental_sync(source="./my_notes/")
print(report)
```

```text
SyncReport(discovered=2, bronze_upserts=1, silver_chunks=1,
           embedded=1, sink_upserts=1, sink_deletes=0, ...)
```

Chỉ file đã thay đổi được tái xử lý. Đó là incremental sync.

## Tiếp theo

- Chuyển sang embedder và sink thực: xem [Sinks module](../modules/sinks.md) và [Embedder module](../modules/embedder.md).
- Cắm parser mạnh hơn (docling, unstructured): xem [BYOP guide](../guides/custom-parser.md).
- Vector search không cần DB ngoài: xem [NativeLakeSink](../modules/native_lake.vi.md).
- Production-grade: đọc [Enterprise hardening](../architecture/enterprise-hardening.vi.md).
- Chuyển từ ổ đĩa local lên cloud: cùng code, chỉ cần đổi `storage_uri` sang `s3://...`, `abfss://...`, hoặc `gs://...` và truyền credential qua `storage_options=...`.
