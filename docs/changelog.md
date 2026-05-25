# Changelog

The full release history is maintained in [`CHANGELOG.md`](https://github.com/lake4rag/lake4rag/blob/main/CHANGELOG.md) at the root of the repository, in [Keep a Changelog](https://keepachangelog.com/) format.

The most recent release is summarised below.

## 0.1.0 -- 2026-05-15

Initial public release.

### Added

- **Pipeline orchestrator** (`RAGPipeline`) with the fluent builder API and the high-level `run_incremental_sync()` entry point.
- **Medallion storage layer** (`DeltaLakeStorage`) backed by `delta-rs` (`deltalake`), no JVM required.
- **Ingestor** (`FileSystemIngestor`) with content-hash deduplication.
- **Parser module** with the **Bring Your Own Parser** (BYOP) contract plus `SimpleTextParser` and `FastPDFParser` defaults.
- **Processor** (`PolarsProcessor`) with `recursive`, `token`, and `semantic` chunking strategies.
- **Embedder** with `VoyageEmbedder`, `OpenAIEmbedder`, and `HashEmbedder` (test stub), backed by `tenacity` retries.
- **Sinks**: `PgVectorSink`, `MongoVectorSink`, `QdrantSink`, `MilvusSink`, `PineconeSink`, `InMemorySink`.
- **Incremental sync** powered by Delta Change Data Feed.
- **Configuration** via Python builder calls or YAML, with `${ENV}` interpolation.
- **Documentation site** built with MkDocs Material.
- **Apache 2.0** licensing, `NOTICE` attribution file, per-file license headers.
- **CI/CD** via GitHub Actions (lint, type-check, unit tests on Py3.10/3.11/3.12, docs build, PyPI publish).
