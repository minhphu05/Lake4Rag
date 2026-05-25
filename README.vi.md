<p align="center">
  <img src="assets/lake4rag-logo.png" alt="Lake4Rag" width="320"/>
</p>

<h1 align="center">Lake4Rag</h1>

<p align="center">
  <strong>Framework data pipeline cho RAG hiệu năng cao và stateful,<br/>
  sử dụng Polars + delta-rs trên kiến trúc Medallion.</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>Tiếng Việt</strong>
</p>

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/lake4rag.svg)](https://pypi.org/project/lake4rag/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/lake4rag.svg?label=PyPI%20downloads)](https://pypi.org/project/lake4rag/)
[![CI](https://github.com/lake4rag/lake4rag/actions/workflows/ci.yml/badge.svg)](https://github.com/lake4rag/lake4rag/actions/workflows/ci.yml)
[![CodeQL](https://github.com/lake4rag/lake4rag/actions/workflows/codeql.yml/badge.svg)](https://github.com/lake4rag/lake4rag/actions/workflows/codeql.yml)
[![codecov](https://codecov.io/gh/lake4rag/lake4rag/graph/badge.svg)](https://codecov.io/gh/lake4rag/lake4rag)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/lake4rag/lake4rag/badge)](https://scorecard.dev/viewer/?uri=github.com/lake4rag/lake4rag)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-blue.svg)](http://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://pre-commit.com/)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-526CFE)](https://lake4rag.github.io/lake4rag/)

Lake4Rag biến một object store thuần (ADLS, S3, GCS, MinIO, hoặc ổ cứng laptop) thành một pipeline xử lý dữ liệu **stateful, có versioning, đồng bộ incremental** cho Retrieval-Augmented Generation — không cần Spark, JVM, hay runtime nặng nề nào.

Nó cố ý **nhẹ, nhanh, pluggable**: chọn parser, embedder, và vector database phù hợp với stack của bạn, Lake4Rag lo phần boring-but-critical ở giữa (state, deduplication, change-data-capture, retries, batching).

---

## Mục lục

- [Tại sao Lake4Rag?](#tại-sao-lake4rag)
- [Kiến trúc](#kiến-trúc)
- [Cài đặt](#cài-đặt)
- [Quickstart (5 dòng)](#quickstart-5-dòng)
- [Khái niệm cốt lõi](#khái-niệm-cốt-lõi)
- [Tổng quan các module](#tổng-quan-các-module)
- [Bring Your Own Parser (BYOP)](#bring-your-own-parser-byop)
- [Sinks được hỗ trợ](#sinks-được-hỗ-trợ)
- [Vector search không cần DB ngoài (NativeLakeSink)](#vector-search-không-cần-db-ngoài-nativelakesink)
- [Phòng thủ Enterprise](#phòng-thủ-enterprise)
- [Đóng góp](#đóng-góp)
- [Giấy phép](#giấy-phép)

---

## Tại sao Lake4Rag?

Phần lớn các "RAG framework" dừng ở mức *"gọi API embedding rồi nhét vector vào database"*. Cách đó hoạt động cho demo 10 trang. Nó sụp đổ ở quy mô doanh nghiệp khi:

- Tài liệu thay đổi. Có cái bị xóa. Có cái được crawl lại. Bạn không muốn re-embed mọi thứ mỗi đêm.
- Bạn cần **audit trail**: phiên bản nào của luật / hợp đồng / chính sách đã sinh ra câu trả lời này?
- Bạn không thể trả tiền cho Spark cluster spin-up 30 phút chỉ để ingest 200 PDF mới.
- Bạn không muốn bị khoá vào một vector database duy nhất mãi mãi.

Lake4Rag coi corpus RAG là một **data product có versioning** nằm trên một lakehouse thực thụ, không phải là ETL script chạy 1 lần.

| Tính chất | Script truyền thống | Lake4Rag |
|---|---|---|
| Storage | Folder pickles / per-doc JSON | Bảng Delta Lake (Bronze / Silver / Gold) |
| Engine | Pandas + Python loops | **Polars** (Rust) — vectorized, multi-threaded |
| Lakehouse runtime | Spark + JVM (~2 GB RAM, start chậm) | **delta-rs** (Rust) — `pip install`, không JVM |
| State management | "Đã embed cái này chưa?" track trong spreadsheets | **Content-hash dedup + Delta Change Data Feed** |
| Sync incremental | "Re-index mọi thứ" | Upsert / delete chỉ phần thay đổi |
| Vector DB | Hard-coded vào một vendor | **Sinks pluggable** (pgvector, Mongo, Qdrant, Milvus, Pinecone, NativeLake, …) |
| Parser | Hard-coded vào một thư viện PDF | **Bring Your Own Parser** (BYOP) |

---

## Kiến trúc

Lake4Rag tổ chức corpus RAG theo **Medallion Architecture** trên Delta Lake.

```
                    ┌─────────────────────────────────────────────────────────────┐
                    │                    LAKE4RAG (Compute Engine)                 │
                    │                                                              │
  ┌──────────┐      │  ┌──────────┐   ┌──────────┐   ┌───────────┐                │
  │  Source  │ ───► │  │ Ingestor │──►│  Parser  │──►│ Processor │                │
  │  (web /  │      │  │ (BYOH*)  │   │ (BYOP**) │   │  Polars   │                │
  │  files)  │      │  └────┬─────┘   └────┬─────┘   │  chunker  │                │
  └──────────┘      │       │              │         └─────┬─────┘                │
                    │       ▼              ▼               ▼                       │
                    │  ┌────────┐     ┌────────┐      ┌────────┐    ┌──────────┐  │
                    │  │ BRONZE │ ──► │ SILVER │ ───► │  GOLD  │──► │  Syncer  │  │
                    │  │  (raw) │     │ (chunks)│      │(vectors)│   │   (CDF)  │  │
                    │  └────────┘     └────────┘      └────┬───┘    └────┬─────┘  │
                    │                                      │              │        │
                    │                Delta Lake (delta-rs)                │        │
                    └─────────────────────────────────────────────────────┼────────┘
                                                                          │
                       ┌──────────────────────────────────────────────────┴────┐
                       │                       Vector Sinks                     │
                       │ NativeLake • pgvector • MongoDB • Qdrant • Milvus     │
                       │             • Pinecone • custom của bạn               │
                       └────────────────────────────────────────────────────────┘
```

| Lớp | Sống ở đây | Schema (cột chính) |
|---|---|---|
| **Bronze** | Tài liệu thô như đã ingest. Một row = một file nguồn. | `doc_id`, `source_uri`, `raw_text`, `content_hash`, `ingested_at`, `metadata` |
| **Silver** | Text đã clean, chunked. Một row = một chunk. | `chunk_id`, `doc_id`, `chunk_index`, `text`, `token_count`, `metadata` |
| **Gold** | Chunks kèm embeddings. **Source of Truth** cho sinks downstream. | `chunk_id`, `doc_id`, `text`, `vector` (List<Float32>), `model`, `embedded_at` |
| **Sink** | Vector DB ngoại. Giữ sync qua Delta Change Data Feed. | Tùy sink |

**Bảng Gold là Source of Truth**. Mọi vector database chỉ là *materialised view* của Gold. Mất Qdrant cluster? Tái tạo từ Gold trong vài phút. Muốn migrate từ MongoDB sang pgvector? Cũng vậy.

---

## Cài đặt

```bash
# Core (Polars + delta-rs + framework)
pip install lake4rag

# Với một sink theo lựa chọn (pick một hoặc nhiều)
pip install "lake4rag[pgvector]"
pip install "lake4rag[mongodb]"
pip install "lake4rag[qdrant]"
pip install "lake4rag[milvus]"
pip install "lake4rag[pinecone]"
pip install "lake4rag[native_lake]"   # NativeLakeSink với HNSW (USearch)

# Với một embedder
pip install "lake4rag[voyage]"     # Voyage AI
pip install "lake4rag[openai]"     # OpenAI
pip install "lake4rag[local]"      # sentence-transformers local

# Với PDF parser (lightweight default)
pip install "lake4rag[pdf]"        # PyMuPDF (fitz)

# Cloud storage credential providers
pip install "lake4rag[azure]"      # ADLS Gen2
pip install "lake4rag[aws]"        # S3
pip install "lake4rag[gcs]"        # Google Cloud Storage

# Hoặc lấy mọi thứ một lần
pip install "lake4rag[all]"
```

> **Không JVM. Không Spark.** Mọi thứ ship dưới dạng Python wheel bình thường và chạy mượt trên VM 2 GB, laptop, trong Lambda, Databricks notebook — bất cứ đâu CPython chạy được.

---

## Quickstart (5 dòng)

```python
from lake4rag import RAGPipeline, PolarsProcessor, NativeLakeSink
from lake4rag.embedder import VoyageEmbedder

pipeline = (
    RAGPipeline(storage_uri="abfss://rag-lake@myaccount.dfs.core.windows.net/")
    .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
    .with_embedder(VoyageEmbedder(model="voyage-2", batch_size=128))
    .with_sink(NativeLakeSink(engine="auto"))   # Vector search ngay trên Delta!
)
pipeline.run_incremental_sync(source="raw_crawled_data/")

# Tìm kiếm:
results = pipeline.search("Quy định nghỉ phép năm 2026", top_k=5, filter={"department": "HR"})
```

Vậy thôi. Lần chạy đầu là full ingest. Mọi lần chạy sau chỉ xử lý phần thay đổi — Lake4Rag dùng content hashes + Delta CDF để tính diff.

### Quickstart local-only (không cloud, không API)

```python
from lake4rag import RAGPipeline
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.embedder import MockEmbedder
from lake4rag.sinks import InMemorySink

pipeline = (
    RAGPipeline(storage_uri="file:///tmp/lake4rag-demo")
    .with_parser(SimpleTextParser())
    .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
    .with_embedder(MockEmbedder(dim=64))
    .with_sink(InMemorySink())
)

pipeline.run_incremental_sync(source="./my_notes/")
print(pipeline.search("kiến trúc medallion là gì?", top_k=3))
```

---

## Khái niệm cốt lõi

### 1. Tách biệt compute / storage

Lake4Rag là **compute engine**. Nó không bao giờ sở hữu bytes của bạn. Bạn trỏ nó tới một URI object store; nó dựng các bảng Bronze / Silver / Gold ở đó rồi đi.

```
file:///tmp/lake4rag-demo/                  # ổ đĩa local (dev)
s3://my-bucket/rag-lake/                    # AWS S3
abfss://rag@account.dfs.core.windows.net/   # Azure ADLS Gen2
gs://my-bucket/rag-lake/                    # GCP GCS
s3://minio.local:9000/rag-lake/             # MinIO (self-hosted)
```

### 2. Open Table Format (Delta Lake)

Mặc định **Delta Lake** qua [`delta-rs`](https://github.com/delta-io/delta-rs). Cho miễn phí:

- ACID transactions trên object storage thuần.
- `MERGE INTO` cho upsert rẻ tiền (chìa khóa cho incremental sync).
- **Time-travel** — query corpus như nó tồn tại hôm qua, tuần trước, trước khi luật sư đổi điều khoản 4.
- **Change Data Feed (CDF)** — Syncer subscribe vào "cái gì đã thay đổi ở Gold?" thay vì full re-scan.
- Không JVM. Không Spark. Pure Rust ở dưới, gọi từ Python.

### 3. Stateful RAG (incremental sync)

```
┌─────────────────────────────────────────────────────────┐
│  pipeline.run_incremental_sync()                         │
│                                                          │
│   1. Hash mọi input file → drop duplicates               │
│   2. MERGE rows mới vào Bronze                           │
│   3. Re-chunk chỉ Bronze rows hash thay đổi              │
│   4. Embed chỉ Silver chunks chưa có trong Gold          │
│   5. Đọc Delta CDF trên Gold (từ sync version trước)     │
│   6. Upsert vectors mới / delete vectors removed ở sink  │
└─────────────────────────────────────────────────────────┘
```

Không còn "wipe index và re-embed mọi thứ" panic. Lake4Rag biết chính xác cái gì đã thay đổi.

### 4. Pipeline Rust-to-Rust

```
   Polars (Rust, Arrow)  ──── zero-copy ───►  delta-rs (Rust, Arrow)  ──►  Parquet trên object store
```

Cả Polars và delta-rs đều nói Apache Arrow native. Hand DataFrame từ một sang cái kia là pointer swap, không phải `.to_pandas().to_csv()` round-trip. Kết quả: **corpora kích thước GB xử lý trong vài giây, không phải vài giờ.**

---

## Tổng quan các module

| Module | Làm gì | Implementation mặc định |
|---|---|---|
| `lake4rag.ingestor` | Pull bytes/text vào Bronze. Tính content hashes cho dedup. | `FileSystemIngestor` (local & cloud URIs) |
| `lake4rag.parsers` | Biến raw bytes thành DataFrame Polars 3 cột. **Pluggable (BYOP).** | `SimpleTextParser`, `FastPDFParser` (PyMuPDF) |
| `lake4rag.chunkers` | Vectorized cleaning + chunking. Pure Polars / Arrow. | `RecursiveCharacterChunker`, `FixedSizeChunker`, `TokenChunker`, `SentenceChunker` (kèm abbrev_aware), `MarkdownHeaderChunker` |
| `lake4rag.embedder` | Batched, retried, rate-limited embedding API calls. | `VoyageEmbedder`, `OpenAIEmbedder`, `LocalSentenceTransformersEmbedder`, `MockEmbedder` |
| `lake4rag.sinks` | Push Gold rows vào vector DB qua CDF-driven upsert/delete. | `NativeLakeSink`, `PgVectorSink`, `MongoVectorSink`, `QdrantSink`, `MilvusSink`, `PineconeSink`, `InMemorySink` |
| `lake4rag.storage` | Wrap Delta Lake reads/writes cho Bronze/Silver/Gold. | `DeltaLakeStorage` |
| `lake4rag.pipeline` | Orchestrate những thứ trên. | `RAGPipeline` |

---

## Parsers: một universal default + Bring Your Own (BYOP)

Corpora trong thực tế lộn xộn: PDF, DOCX, PPTX, XLSX, CSV, JSON, HTML, EPUB, RTF, cộng hàng ngàn file text và source-code. Lake4Rag ship sẵn **`UniversalParser`** — một parser cắm vào dùng được ngay, xử lý mọi format phổ biến với defaults hợp lý và graceful degradation:

```python
from lake4rag import RAGPipeline, UniversalParser

pipeline = (
    RAGPipeline(storage_uri="s3://my-corpus/lake/")
    .with_parser(UniversalParser())   # xử lý .pdf, .docx, .pptx, .xlsx, .csv, .json, .html, .epub, .md, code, ...
    .with_embedder(VoyageEmbedder(model="voyage-2"))
    .with_sink(NativeLakeSink(engine="auto"))
)
```

Cần OCR cho PDF scanned nhưng default OK cho mọi thứ khác? Override chỉ một extension:

```python
parser = UniversalParser()
parser.register_handler(".pdf", MyOcrHandler())
pipeline.with_parser(parser)
```

Hoặc thay parser hoàn toàn (cửa thoát BYOP) — implement `BaseParser` từ scratch:

```python
from lake4rag.parsers import BaseParser
import polars as pl

class MyDoclingParser(BaseParser):
    name = "docling"
    def parse(self, file_path: str) -> pl.DataFrame:
        # ... dùng docling / unstructured / Textract / OCR in-house của bạn ...
        return pl.DataFrame({"doc_id": [...], "raw_text": [...], "metadata": [...]})
```

Core của Lake4Rag ship với **không heavy ML deps**. Office / books / web handlers là bundle opt-in ~25 MB:

```bash
pip install 'lake4rag[universal]'
```

---

## Sinks được hỗ trợ

Bảng Gold là **single source of truth**. Sinks là views thay thế được.

| Sink | Tốt cho | Extra dep |
|---|---|---|
| **`NativeLakeSink`** ✨ | **Vector search trực tiếp trên Delta table — $0 infra, không external DB, full data residency.** | (core; `pip install lake4rag[native_lake]` cho HNSW) |
| **`PgVectorSink`** | Stack relational ACID-strict, team Postgres ops sẵn có, joins giữa vectors và bảng business. | `pip install lake4rag[pgvector]` |
| **`MongoVectorSink`** | Corpora dạng document với metadata JSON phong phú + Atlas Vector Search. | `pip install lake4rag[mongodb]` |
| **`QdrantSink`** | Self-hosted, payload filtering, free tier hào phóng. | `pip install lake4rag[qdrant]` |
| **`MilvusSink`** | Corpora khổng lồ, GPU-accelerated indexes, on-prem. | `pip install lake4rag[milvus]` |
| **`PineconeSink`** | Managed SaaS, không ops. | `pip install lake4rag[pinecone]` |
| **`InMemorySink`** | Tests, demos, notebooks. | (built-in) |

---

## Vector search không cần DB ngoài (NativeLakeSink)

Bỏ qua hoàn toàn hóa đơn $5,000/tháng của Pinecone. Tính năng đỉnh nhất của Lake4Rag là `NativeLakeSink`: bảng Gold Delta của bạn **chính là** vector store, search chạy trong process Python qua NumPy SIMD (exact KNN dưới 1M rows) hoặc USearch HNSW (approximate KNN ở quy mô tỉ vector). Index HNSW serialize lại vào cùng bucket dưới dạng **Shadow Index** nên cold start skip rebuild.

```python
from lake4rag import RAGPipeline, NativeLakeSink

pipeline = RAGPipeline(storage_uri="s3://my-company-data/medallion/")
pipeline.with_sink(NativeLakeSink(engine="auto"))   # brute-force hoặc HNSW tự động

results = pipeline.search(
    query="Quy định nghỉ phép năm 2026",
    top_k=5,
    filter={"department": "HR"},        # filter trên Gold metadata
)
```

Xem [`docs/modules/native_lake.vi.md`](docs/modules/native_lake.vi.md) để có thiết kế đầy đủ (engines, persistence, trade-offs, khi nào không nên dùng).

---

## Phòng thủ Enterprise

Lake4Rag bake sẵn 5 cơ chế phòng thủ rủi ro chí mạng + 3 tối ưu storage cấp thấp:

1. **OOM defense** — `streaming_batch_size` bound RAM dù corpus to thế nào.
2. **Small File Problem** — auto-compaction + Z-Order sau mỗi sync.
3. **Poison Pill** — Dead Letter Queue cho parser failures với full forensics.
4. **Split-Brain Sync** — sink-side watermark + idempotent UPSERT.
5. **Semantic boundary loss** — `SentenceChunker(sent_tokenize="abbrev_aware")` nhận diện 80+ abbreviations English + Vietnamese.
6. **FixedSizeList + Float16/BFloat16 downcast** — vector column ~70% nhỏ hơn trên disk.
7. **Z-Ordering** — file skipping 99%+ cho cascade-delete reads.
8. **Tombstone-aware CDF** — skip vector column cho delete events, tiết kiệm bandwidth.

Đọc chi tiết tại [docs/architecture/enterprise-hardening.vi.md](docs/architecture/enterprise-hardening.vi.md) và [docs/architecture/storage-internals.vi.md](docs/architecture/storage-internals.vi.md).

---

## So sánh với LangChain

Chúng tôi đã làm so sánh trung thực, từng điểm một, giữa Lake4Rag và LangChain — cả những thứ đã port (5 thứ: `Language` enum, `HTMLHeaderChunker`, `EmbeddingCache`, MMR search, Parent-doc retrieval) lẫn những thứ cố ý không làm (LLM wrappers, chains, agents, prompt templates, SQL `RecordManager`).

Đọc tại **[docs/comparison_langchain.vi.md](docs/comparison_langchain.vi.md)** ([English](docs/comparison_langchain.md)).

```python
from lake4rag import Language, RecursiveCharacterChunker, HTMLHeaderChunker
from lake4rag.embedder import VoyageEmbedder, EmbeddingCache

py_chunker = RecursiveCharacterChunker.from_language(Language.PYTHON)
html_chunker = HTMLHeaderChunker(max_depth=3)

cached_embedder = EmbeddingCache(
    VoyageEmbedder(model="voyage-2"),
    cache_path="./.embed_cache.jsonl",
)

# Search-side: MMR for diversity, parent-doc for full-context retrieval
sink.search_mmr(query_vec, k=5, lambda_mult=0.5)
sink.search_with_parent_doc(query_vec, k=5, unique=True)
```

---

## Đóng góp

Chúng tôi welcome contributions. Đọc [`CONTRIBUTING.md`](CONTRIBUTING.md) cho:

- Setup dev local (`pip install -e ".[dev,all]"`)
- Code style (`ruff`, `mypy`)
- Layout tests (`pytest -m "not integration"`)
- Cách viết `Sink` hoặc `Parser` mới
- Pull request checklist

---

## Giấy phép

Lake4Rag được phát hành dưới [Apache License, Version 2.0](LICENSE).

Apache 2.0 license bao gồm **patent grant** rõ ràng — mỗi contributor tự động cấp phép mọi patents họ giữ trên contributions. Điều đó khiến Lake4Rag an toàn cho doanh nghiệp adopt.

Xem [`NOTICE`](NOTICE) cho third-party attributions.

---

<sub>**Lake4Rag** — *vì corpus RAG của bạn xứng đáng có một lakehouse thực thụ, không phải đống pickles.*</sub>
