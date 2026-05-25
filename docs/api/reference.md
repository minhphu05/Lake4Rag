# API reference

The following pages are auto-generated from the in-source docstrings via [`mkdocstrings`](https://mkdocstrings.github.io/).

## Pipeline

::: lake4rag.pipeline
    options:
      members:
        - RAGPipeline
        - SyncReport

## Configuration

::: lake4rag.config
    options:
      members:
        - PipelineConfig
        - StorageConfig
        - IngestorConfig
        - ParserConfig
        - ProcessorConfig
        - EmbedderConfig
        - SinkConfig

## Storage

::: lake4rag.storage.base
    options:
      members:
        - BaseStorage
        - StorageLayer
        - ChangeEvent

::: lake4rag.storage.delta
    options:
      members:
        - DeltaLakeStorage

::: lake4rag.storage.maintenance
    options:
      members:
        - MaintenanceConfig
        - MaintenanceReport
        - MaintenanceRunner

::: lake4rag.storage.vector_optimization
    options:
      members:
        - VectorStorageConfig
        - cast_vector_for_storage
        - cast_vector_from_storage

## Ingestor

::: lake4rag.ingestor.base
    options:
      members:
        - BaseIngestor
        - SourceItem

::: lake4rag.ingestor.filesystem
    options:
      members:
        - FileSystemIngestor

## Parsers

::: lake4rag.parsers.base
    options:
      members:
        - BaseParser

::: lake4rag.parsers.text
    options:
      members:
        - SimpleTextParser

::: lake4rag.parsers.pdf
    options:
      members:
        - FastPDFParser

::: lake4rag.parsers.auto
    options:
      members:
        - AutoParser

::: lake4rag.parsers.universal
    options:
      members:
        - UniversalParser
        - HandlerResult
        - ExtensionHandler

## Processors

::: lake4rag.processors.base
    options:
      members:
        - BaseProcessor

::: lake4rag.processors.polars_processor
    options:
      members:
        - PolarsProcessor

## Chunkers

::: lake4rag.chunkers.base
    options:
      members:
        - BaseChunker

::: lake4rag.chunkers.recursive
    options:
      members:
        - RecursiveCharacterChunker

::: lake4rag.chunkers.fixed_size
    options:
      members:
        - FixedSizeChunker

::: lake4rag.chunkers.token
    options:
      members:
        - TokenChunker

::: lake4rag.chunkers.sentence
    options:
      members:
        - SentenceChunker

::: lake4rag.chunkers.markdown_header
    options:
      members:
        - MarkdownHeaderChunker

::: lake4rag.chunkers.registry
    options:
      members:
        - get_chunker
        - register_chunker

## Embedder

::: lake4rag.embedder.base
    options:
      members:
        - BaseEmbedder
        - EmbedderResult

::: lake4rag.embedder.mock
    options:
      members:
        - MockEmbedder
        - HashEmbedder

::: lake4rag.embedder.cost
    options:
      members:
        - CostTracker

::: lake4rag.embedder.batching
    options:
      members:
        - pack_batches
        - whitespace_token_count

::: lake4rag.embedder.retry
    options:
      members:
        - make_retry_controller
        - make_async_retry_controller
        - call_with_retry

::: lake4rag.embedder.local
    options:
      members:
        - LocalSentenceTransformersEmbedder

::: lake4rag.embedder.registry
    options:
      members:
        - get_embedder
        - register_embedder

::: lake4rag.embedder.voyage
    options:
      members:
        - VoyageEmbedder

::: lake4rag.embedder.openai
    options:
      members:
        - OpenAIEmbedder

## Sinks

::: lake4rag.sinks.base
    options:
      members:
        - BaseSink
        - SinkCapabilities
        - SinkStats
        - SinkWriteResult
        - SinkError
        - TransientSinkError
        - FatalSinkError

::: lake4rag.sinks.runner
    options:
      members:
        - SinkRunner
        - chunked

::: lake4rag.sinks.registry
    options:
      members:
        - get_sink
        - register_sink

::: lake4rag.sinks.inmemory
    options:
      members:
        - InMemorySink

::: lake4rag.sinks.native_lake
    options:
      members:
        - NativeLakeSink

### Native search engines

::: lake4rag.sinks._native.base
    options:
      members:
        - SearchEngine
        - build_filter_mask

::: lake4rag.sinks._native.brute_force
    options:
      members:
        - BruteForceEngine

::: lake4rag.sinks._native.hnsw
    options:
      members:
        - HNSWEngine

::: lake4rag.sinks.pgvector
    options:
      members:
        - PgVectorSink

::: lake4rag.sinks.mongodb
    options:
      members:
        - MongoVectorSink

::: lake4rag.sinks.qdrant
    options:
      members:
        - QdrantSink

::: lake4rag.sinks.milvus
    options:
      members:
        - MilvusSink

::: lake4rag.sinks.pinecone
    options:
      members:
        - PineconeSink

## Utilities

::: lake4rag.utils.schemas
    options:
      members:
        - PARSER_OUTPUT_SCHEMA
        - BRONZE_SCHEMA
        - SILVER_SCHEMA
        - GOLD_SCHEMA
        - validate_schema
        - SchemaError

::: lake4rag.utils.hashing
    options:
      members:
        - stable_text_hash
        - stable_bytes_hash
        - chunk_id

::: lake4rag.utils.logging
    options:
      members:
        - get_logger

## Testing helpers

::: lake4rag.testing.helpers
    options:
      members:
        - assert_valid_parser
        - assert_valid_chunker
        - assert_valid_embedder
        - assert_valid_sink

::: lake4rag.testing.conformance
    options:
      members:
        - BaseParserConformance
        - BaseChunkerConformance
        - BaseEmbedderConformance
        - BaseSinkConformance
        - sample_bronze_df
        - sample_silver_df
        - sample_gold_df
