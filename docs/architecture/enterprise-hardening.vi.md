# Enterprise hardening: 5 rủi ro chí mạng Lake4Rag phòng thủ

Xây dựng một RAG pipeline sống sót trong môi trường production với corpus 50 GB, multi-tenant, cron mỗi giờ là chuyện hoàn toàn khác với việc làm nó chạy trong Jupyter notebook. Trang này document 5 cơ chế phòng thủ Lake4Rag bake vào framework để team bạn không phải khám phá chúng vào lúc 3 giờ sáng.

## 1. Bảo vệ OOM (Out-of-Memory) — streaming batches

**Rủi ro.** Polars nhanh chính vì load data vào RAM. Thả 50 GB PDF pháp lý vào ingestor, eager pipeline sẽ cố chunk mọi document cùng lúc — sập VM 2 GB, SageMaker Processing job, hoặc Lambda đụng giới hạn memory.

**Giải pháp.** Pipeline hỗ trợ **streaming batch mode** xử lý source items đã discover theo các vòng kích thước cố định.

```python
from lake4rag import RAGPipeline

pipeline = RAGPipeline(
    storage_uri="s3://my-data/medallion/",
    streaming_batch_size=200,      # 200 source files mỗi vòng Bronze->Silver->Gold
)
```

Khi `streaming_batch_size > 0`:

1. Ingestor vẫn discover toàn bộ 50,000 source URIs cùng lúc (rẻ — chỉ là directory listing, không phải read).
2. Pipeline lặp qua chúng theo chunks 200, chạy full Bronze -> Silver -> Gold cho mỗi chunk.
3. RAM usage bound bởi *một batch worth of files*, bất kể tổng kích thước corpus.
4. Sink sync chạy 1 lần ở cuối (CDF picks up mọi thứ mới theo thứ tự).

`SyncReport.batches_processed` báo cáo số rounds pipeline đã thực hiện. Layer-level counts (`bronze_upserts`, `silver_chunks`, `embedded_chunks`) accumulate qua các batches.

## 2. Small-File Problem — auto-compaction

**Rủi ro.** Sync incremental mỗi 5 phút append một Parquet bé tí vào Gold per run. Sau 30 ngày bạn có ~8,600 file kích thước < 1 KB trong một layer duy nhất. Read tiếp theo scan tất cả, latency từ giây thành phút.

**Giải pháp.** Lake4Rag's pipeline chạy một **auto-maintenance pass** ở cuối mỗi sync. Runner đếm active files trong mỗi layer; nếu vượt threshold, nó issue Delta `OPTIMIZE` (bin-packing compaction) gom small files thành targets 256 MB.

```python
from lake4rag import RAGPipeline
from lake4rag.storage import MaintenanceConfig, StorageLayer

pipeline = RAGPipeline(
    storage_uri="s3://my-data/medallion/",
    maintenance=MaintenanceConfig(
        enabled=True,
        compact_threshold=50,
        target_compact_size_bytes=256 * 1024 * 1024,
        per_layer_thresholds={
            StorageLayer.GOLD: 200,              # cho phép nhiều files hơn ở Gold
        },
        z_order_columns={
            StorageLayer.GOLD: ["doc_id", "content_hash"],
        },
        vacuum_after_optimize=False,             # off mặc định
        vacuum_retention_hours=168,              # 7 ngày, chỉ khi vacuum on
    ),
)
```

`SyncReport.maintenance` ghi nhận cái gì đã compacted (kèm số files trước & sau) và cái gì đã vacuumed. Tắt runner với `maintenance=MaintenanceConfig(enabled=False)`.

## 3. Poison Pill — Dead Letter Queue

**Rủi ro.** Với BYOP (Bring Your Own Parser), users cắm parsers Python tùy ý. Một file PDF corrupted trong 10,000 file ném exception unhandled, pipeline crash, 9,999 file còn lại ngừng được xử lý.

**Giải pháp.** Mỗi parser call wrap trong `try / except`. Khi failure, Lake4Rag capture file URI, doc-id, exception type, message, và **full traceback** vào một bảng Delta tại `<storage_uri>/quarantine/`. Pipeline tiếp tục chạy.

```python
report = pipeline.run_incremental_sync(source="raw_docs/")
print(report.quarantined)        # 1 (file xấu được isolate)
print(report.bronze_upserts)     # 9,999 (phần còn lại an toàn)
```

Inspect DLQ bất cứ lúc nào:

```python
dlq = pipeline.list_quarantine()
# shape: (1, 9)
# Có columns: source_uri, doc_id, parser_name, error_type, error_message,
# stack_trace, quarantined_at, metadata, retry_count
```

Sau khi fix vấn đề (ví dụ update parser, hoặc OCR bằng tay file PDF xấu), re-attempt:

```python
# Retry mọi URI trong DLQ.
pipeline.requeue_quarantine()

# Hoặc chỉ một list cụ thể.
pipeline.requeue_quarantine([
    "s3://my-bucket/legal/0001-broken.pdf",
])
```

URIs reparse thành công bị remove khỏi DLQ; còn lại stay với `retry_count` tăng cho forensics.

## 4. Split-brain DB Consistency — sink-side watermarks + idempotent UPSERT

**Rủi ro.** Pipeline đã đọc 50,000 events từ Gold's CDF và đang giữa chừng push sang MongoDB. Đứt mạng ở row 20,000. Lần sync sau cần biết chính xác đã dừng ở đâu để không (a) double-insert 20,000 đầu hoặc (b) drop 30,000 cuối.

**Giải pháp.** Hai cơ chế làm việc cùng nhau:

1. **Idempotent UPSERT** keyed bởi `chunk_id`. Mọi sink Lake4Rag's `upsert()` là `INSERT ... ON CONFLICT DO UPDATE` (pgvector), `bulkWrite([UpdateOne, upsert=True])` (Mongo), `client.upsert(...)` (Qdrant / Milvus / Pinecone). Gửi cùng một row hai lần cho ra cùng final state.

2. **Sink-side watermark.** Mỗi sink có thể implement `read_watermark() -> int | None` và `write_watermark(version)`. Watermark sống **bên trong sink** — một bảng `lake4rag_meta` nhỏ (Postgres), collection (Mongo / Milvus / Qdrant), hoặc sentinel vector (Pinecone). Sau khi đứt mạng bạn hỏi sink "version nào bạn thực sự nhận được?" thay vì tin local checkpoint có thể stale.

| Sink | Vị trí lưu watermark |
|---|---|
| `InMemorySink` / `NativeLakeSink` | In-process attribute |
| `PgVectorSink` | Bảng `lake4rag_meta` (`sink_name`, `key`, `value`) |
| `MongoVectorSink` | Collection `lake4rag_meta` |
| `QdrantSink` | Collection sibling `<col>_meta` |
| `MilvusSink` | Collection sibling `<col>_meta` |
| `PineconeSink` | Sentinel vector trong namespace `__lake4rag_meta__` |

Sau crash sink, lần `pipeline.run_incremental_sync()` tiếp theo đọc watermark, hỏi Gold "events từ version N", và replay chỉ rows đã miss. Idempotent UPSERT lo phần còn lại.

## 5. Mất ranh giới ngữ nghĩa — abbreviation-aware sentence tokenizer

**Rủi ro.** Một regex sentence splitter ngây thơ kiểu `[^.!?]+[.!?]+` shred text thực:

```text
"Công ty T.N.H.H. có trụ sở tại U.S.A. đang kinh doanh tốt."
```

thành 7 fragments vô nghĩa thay vì 1 sentence, retrieval relevance giảm 10-30 % qua đêm.

**Giải pháp.** `SentenceChunker` ship một strategy opt-in `sent_tokenize="abbrev_aware"` nhận diện 80+ abbreviations **English** + **Vietnamese** phổ biến qua approach two-pass mask-and-restore (về bản chất là negative lookbehind):

```python
from lake4rag.chunkers import SentenceChunker

chunker = SentenceChunker(
    chunk_size=512,
    chunk_overlap=1,           # overlap 1 sentence để chunks biên giới chia ngữ cảnh
    sent_tokenize="abbrev_aware",
)

text = "TS. Smith gặp Mr. Jones tại U.S.A. headquarters. Deal đóng."
chunker.chunk_text(text)
# ['TS. Smith gặp Mr. Jones tại U.S.A. headquarters. Deal đóng.']  ← một sentence!
```

List abbreviation mặc định bao gồm titles cá nhân (`Dr.`, `Mr.`, `Mrs.`, `Prof.`), Latin shorthand (`e.g.`, `i.e.`, `etc.`), countries (`U.S.`, `U.K.`, `U.S.A.`), org suffixes (`Inc.`, `Ltd.`, `Co.`), academic titles (`Ph.D.`, `M.D.`), Vietnamese org/title abbreviations (`T.N.H.H.`, `TS.`, `GS.`, `PGS.`, `ThS.`, `TP.`, `Q.`, `P.`), và nhiều hơn nữa.

## Kết hợp tất cả

Cấu hình Lake4Rag production-grade phòng thủ mọi rủi ro trên:

```python
from lake4rag import RAGPipeline, NativeLakeSink, PolarsProcessor
from lake4rag.chunkers import SentenceChunker
from lake4rag.embedder import VoyageEmbedder
from lake4rag.storage import MaintenanceConfig, StorageLayer, VectorStorageConfig

pipeline = RAGPipeline(
    storage_uri="s3://my-corpus/lake4rag/",

    # 1. Phòng thủ OOM — bound RAM bất kể corpus to thế nào.
    streaming_batch_size=500,

    # 2. Phòng thủ small-file — auto-compact + Z-Order sau mỗi sync.
    maintenance=MaintenanceConfig(
        enabled=True,
        compact_threshold=100,
        z_order_columns={
            StorageLayer.GOLD: ["doc_id", "content_hash"],
        },
    ),

    # 3. Phòng thủ poison-pill — ghi parser failures vào DLQ.
    write_quarantine=True,

    # 6. Tối ưu Parquet — FixedSizeList + BFloat16 = ~70% nhỏ hơn.
    vector_storage=VectorStorageConfig(
        use_fixed_size_list=True,
        storage_dtype="bfloat16",
    ),
)

# 5. Abbrev-aware sentence chunking cho text lộn xộn.
pipeline.with_processor(
    PolarsProcessor(
        chunker=SentenceChunker(
            chunk_size=512,
            chunk_overlap=1,
            sent_tokenize="abbrev_aware",
        ),
    ),
)

pipeline.with_embedder(VoyageEmbedder(model="voyage-2"))

# 4. Phòng thủ split-brain — sink-side watermark + idempotent upserts.
# (NativeLakeSink lưu watermark in-process; PgVector / Mongo / etc. lưu sink-side.
# Framework tự pick path đúng.)
pipeline.with_sink(NativeLakeSink(engine="auto", persist_index=True))

report = pipeline.run_incremental_sync(source="s3://my-corpus/raw/")
print(report)
```

Đây là cấu hình chúng tôi recommend cho mọi pipeline vượt ngưỡng 1 GB / 100,000 chunks hoặc chạy theo lịch.
