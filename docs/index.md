# Lake4Rag

<p align="center">
  <img src="assets/lake4rag-logo.png" alt="Lake4Rag" width="280"/>
</p>

> **Lake4Rag is a high-performance, stateful RAG data pipeline framework leveraging Polars + delta-rs and the Medallion Architecture.**

Lake4Rag turns a plain object store (ADLS, S3, GCS, MinIO, or your laptop disk) into a **stateful, versioned, incremental** data pipeline for Retrieval-Augmented Generation -- without dragging in Spark, the JVM, or any other heavyweight runtime.

## In one minute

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

The first run does a full ingest. Every subsequent run only processes what changed.

## Why?

Most "RAG frameworks" stop at *"call the embedding API and shove vectors into a database"*. That works for a 10-page demo. It collapses at enterprise scale, where:

- Documents change. Some get deleted. Some get re-crawled.
- You need an audit trail -- which version of the law / contract / policy produced this answer?
- You can't afford a 30-minute Spark cluster spin-up just to ingest 200 PDFs.
- You don't want to lock yourself into one vector database forever.

Lake4Rag treats your RAG corpus as a **versioned data product** sitting on a real lakehouse, not as a one-off ETL script.

## What's inside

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
        PG[pgvector]
        M[MongoDB]
        Q[Qdrant]
        MV[Milvus]
        PC[Pinecone]
    end
    I --> B
    C --> S
    E --> G
    G -- CDF --> PG
    G -- CDF --> M
    G -- CDF --> Q
    G -- CDF --> MV
    G -- CDF --> PC
```

- **Polars + delta-rs** under the hood: Rust-to-Rust, Arrow zero-copy, no JVM.
- **Bronze / Silver / Gold** Medallion tables on Delta Lake.
- **Bring Your Own Parser** -- subclass `BaseParser`, plug in `docling`, `unstructured`, AWS Textract, anything.
- **Pluggable sinks** -- pgvector, MongoDB Atlas, Qdrant, Milvus, Pinecone, or your own.
- **Incremental sync** -- content-hash dedup + Delta Change Data Feed.

## Where to next?

- New here? Start with the [Quickstart](getting-started/quickstart.md).
- Curious about the design? Read [The Medallion architecture](architecture/medallion.md) and [Stateful RAG](architecture/stateful-rag.md).
- Want to plug in a custom parser? See [Custom parser guide](guides/custom-parser.md).
- Looking for the API? See the [API reference](api/reference.md).

## License

Apache License 2.0 -- enterprise-friendly, with an explicit patent grant. See the [LICENSE](https://github.com/lake4rag/lake4rag/blob/main/LICENSE) file in the repo.
