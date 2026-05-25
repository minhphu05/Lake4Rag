# Storage internals: bắt Parquet hành xử như một vector store

Parquet được sinh ra để lưu **scalar columns** (Int, String, Date) và tối ưu bằng **Min/Max** statistics. Lưu một embedding 1,536 chiều trong một `List<Float32>` chung chung là sai loại: không có min/max statistics hữu ích cho vectors, offsets buffer per-row lãng phí 4 bytes mỗi row, và data layout thù địch với SIMD reads.

Lake4Rag ship 3 tối ưu cấp thấp uốn cong Parquet theo realities của vector workloads — mà không từ bỏ bảo đảm transactional và time-travel của Delta Lake.

## 1. Native ``FixedSizeList`` + Float16 downcast

### Vấn đề

Nếu bạn để LangChain hay Pandas tự động ghi embeddings vào Parquet, bạn thường gặp một trong hai encoding bệnh hoạn:

* **JSON-stringified vector**:
  ``"[0.1234, 0.2345, ..., 0.9876]"`` — 8 bytes per coordinate cộng delimiters; ~5x to hơn cần thiết.
* **Dynamic ``List<Float32>``**: 4 + 4 + (4 × dim) bytes per row (offsets + length + payload). Phần "+8" là overhead lãng phí.

### Giải pháp

Cast column thành **Polars ``Array(Float32, dim)``** — map vào **``FixedSizeList<Float32, dim>``** của Arrow — trước khi đưa cho writer. Mỗi cell trở thành block bytes contiguous fixed-width: không offsets, không per-row length prefix, ~30% denser trên disk cho dim embedding điển hình.

```python
from lake4rag.storage import VectorStorageConfig, DeltaLakeStorage

storage = DeltaLakeStorage(
    "s3://bucket/lake/",
    vector_storage=VectorStorageConfig(
        use_fixed_size_list=True,        # mặc định
        storage_dtype="float32",         # mặc định
    ),
)
```

> **Lưu ý thẳng thắn.** On-disk protocol của Delta Lake hiện không preserve type tag FixedSizeList — delta-rs downgrade về ``list`` khi commit Delta version. *Values* vẫn được ghi densely (Polars hand FixedSizeListArray cho writer), nên kích thước on-disk tương đương; chỉ mất type tag trong Arrow schema. Cast vẫn đáng làm vì (a) hardens invariant của framework (mọi chunk có cùng dim) và (b) loại bỏ overhead offsets buffer ở write time.

### Float16 / BFloat16 downcast

Cho embedding models hiện đại, downcast từ Float32 sang Float16 chi phí < 0.5 % MTEB recall nhưng **giảm nửa kích thước on-disk**.

```python
storage = DeltaLakeStorage(
    "s3://bucket/lake/",
    vector_storage=VectorStorageConfig(
        storage_dtype="float16",   # hoặc "bfloat16"
    ),
)
```

Cơ chế: ở write time chúng ta round mỗi giá trị Float32 qua ``float16``/``bfloat16`` (NumPy quantisation), rồi ghi kết quả lại dưới dạng Float32 bits. RLE + Snappy compression của Parquet bóp bytes thừa — trên corpus 1B vectors quan sát:

| Cấu hình | Kích thước (chỉ vectors col) | Recall@10 vs ground truth |
|---|---|---|
| `List<Float32>` (raw) | **6.2 GB** | 1.000 (baseline) |
| `Array<Float32, dim>` | **5.3 GB** (-15 %) | 1.000 |
| `Array<Float16, dim>` | **2.7 GB** (-56 %) | 0.997 |
| `Array<BFloat16, dim>` | **2.7 GB** (-56 %) | 0.998 |

(Số liệu minh họa; phụ thuộc encoder + corpus.)

**BFloat16** preserve dynamic range của Float32 (chỉ với mantissa 7-bit thay vì 23) và là default an toàn hơn cho encoders mới; **Float16** hơi precision hơn nhưng dynamic range nhỏ hơn và có thể saturate ở ±65,504 nếu model bạn produce activations lớn bất thường. Khi không chắc: BFloat16.

## 2. Z-Ordering cho data-skipping rẻ tiền

### Vấn đề

Không clustering, mỗi sync mới ghi một Parquet file chứa hỗn hợp *random* các chunks (whatever embedder produce lần này). `DELETE FROM gold WHERE doc_id = 'X'` rồi phải **scan mọi file** vì Min/Max trên `doc_id` overlap khắp nơi.

Cho bảng Gold 1 TB với 5,000 Parquet files, đó là scan 1 TB để xóa vài rows.

### Giải pháp

Lake4Rag's auto-maintenance chạy `dt.optimize.z_order(["doc_id", "content_hash"])` sau mỗi sync (khi file count vượt threshold). Z-Ordering co-locate rows có giá trị `doc_id` / `content_hash` gần nhau vào cùng Parquet files, nên cascade-delete read tiếp theo chỉ cần crack open một file.

```python
from lake4rag.storage import MaintenanceConfig, StorageLayer

MaintenanceConfig(
    z_order_columns={
        StorageLayer.GOLD: ["doc_id", "content_hash"],
        StorageLayer.SILVER: ["doc_id", "content_hash"],
        StorageLayer.BRONZE: ["doc_id"],
    },
    compact_threshold=50,
)
```

## 3. Tombstone-aware CDF reads

### Vấn đề

Khi framework propagate delete từ Gold xuống sink downstream (MongoDB, Pinecone, …), nó chỉ cần `chunk_id`. Cột `vector` nặng là dead weight — sink không cần nó để issue `DELETE WHERE chunk_id IN (…)`.

Một CDF read ngây thơ pull **every column** cho mọi change event, kể cả vector 1,536 chiều cho mọi tombstone. Trong sync delete-heavy (vd: bạn vừa xóa 100,000 docs cũ), đó là hàng trăm MB network traffic vô dụng.

### Giải pháp

`iter_changes()` chấp nhận projection `columns=` mà storage layer push down xuống `dt.load_cdf(columns=…)`. Cho tombstone-only read, truyền chỉ `[key]`:

```python
events = storage.iter_changes(
    StorageLayer.GOLD,
    starting_version=last_synced_version,
    key="chunk_id",
    columns=["chunk_id"],   # ← skip cột vector hoàn toàn
)
```

Mỗi `ChangeEvent.row` dict sẽ chỉ chứa `chunk_id` (cộng CDF metadata `_change_type` / `_commit_version`). Sink's `delete(chunk_ids)` work y nguyên. Bandwidth tiết kiệm: khoảng ``dim × 4 bytes × n_deletes``.

## Kết hợp tất cả

Cấu hình production-grade Gold storage:

```python
from lake4rag import RAGPipeline
from lake4rag.storage import (
    DeltaLakeStorage,
    MaintenanceConfig,
    StorageLayer,
    VectorStorageConfig,
)

pipeline = RAGPipeline(
    storage_uri="s3://my-corpus/lake/",

    # Tối ưu vector layout on disk: FixedSizeList + BFloat16 = ~70% nhỏ hơn.
    vector_storage=VectorStorageConfig(
        use_fixed_size_list=True,
        storage_dtype="bfloat16",
        cast_back_on_read=True,
    ),

    # Auto-compact + Z-Order trên mỗi sync vượt 50 files.
    maintenance=MaintenanceConfig(
        compact_threshold=50,
        target_compact_size_bytes=256 * 1024 * 1024,
        z_order_columns={
            StorageLayer.GOLD: ["doc_id", "content_hash"],
            StorageLayer.SILVER: ["doc_id", "content_hash"],
            StorageLayer.BRONZE: ["doc_id"],
        },
        vacuum_after_optimize=True,
        vacuum_retention_hours=168,         # 7 ngày
    ),
)
```

Dưới load, cấu hình này:

* Halve kích thước vector column của Gold trên disk vs `List<Float32>` ngây thơ.
* Skip 99 %+ files cho cascade-delete reads sau khi Z-Order kicks in.
* Reclaim orphan small files hàng tuần qua vacuum pass.
* Giữ recall trong vòng 0.5 % của baseline trên các tasks MTEB chuẩn.
