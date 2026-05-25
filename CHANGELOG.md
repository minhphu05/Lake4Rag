# Changelog

All notable changes to Lake4Rag will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Until version 1.0.0, **minor** version bumps may include breaking changes; they
will be prominently noted under a `### Breaking` heading.

## [Unreleased]

_Nothing yet — please open a PR!_

## [0.2.0] - 2026-05-16

Major feature release. Lake4Rag now ships a one-parser-for-everything
default, vector search **directly on the lake**, five enterprise
defense mechanisms, low-level Parquet storage optimisations, bilingual
docs, and the five most useful LangChain primitives ported into our
Polars-vectorised stack.

### Added -- LangChain-inspired primitives (without LangChain)

After cloning [langchain-ai/langchain](https://github.com/langchain-ai/langchain)
and doing a head-to-head comparison ([docs/comparison_langchain.md](docs/comparison_langchain.md)),
we ported the five primitives that fit Lake4Rag's design and rejected
the ones that don't (LLM wrappers, chains, agents, SQL `RecordManager`).

- **`Language` enum + `RecursiveCharacterChunker.from_language(...)`.**
  Predefined recursive separators for 25+ source-code languages
  (Python, Go, Rust, JS/TS, Java, C/C++, COBOL, SQL, YAML, …).
  Adapted from `langchain-text-splitters` (Apache 2.0 → Apache 2.0),
  attributions kept in the source file.
- **`HTMLHeaderChunker`.** Splits HTML at `<h1>`/`<h2>`/`<h3>`
  boundaries and attaches the breadcrumb path to each chunk's
  metadata (`{"header_path": "Page > Section A > A.1"}`).
  BeautifulSoup preferred, stdlib `html.parser` fallback.
  Fully Polars-vectorised on the DataFrame path.
- **`EmbeddingCache`.** Drop-in cache wrapper around *any*
  `BaseEmbedder`. Two-tier (RAM + JSONL on disk), keyed by
  `sha256(model + text)`, FIFO eviction, honest `CacheStats` so users
  see hit-rate. Complementary to Gold-table content-hash dedup.
- **`NativeLakeSink.search_mmr(...)`** — Maximal Marginal Relevance
  search for diversified top-k. `lambda_mult=1.0` ≡ plain search;
  `lambda_mult=0.0` maxes diversity. Supports metadata filters.
- **`NativeLakeSink.search_with_parent_doc(...)`** — small-to-big
  retrieval: index chunks but return their parent doc texts. When a
  `BaseStorage` is wired, enriches results with `parent_text` from
  Bronze.
- **Comparison docs (EN + VI).** `docs/comparison_langchain.md` and
  `.vi.md` lay out every dimension, what we ported, what we rejected,
  and when to pick which.
- 29 new tests covering all five features. Total test count is now
  **463**.

### Added -- UniversalParser (one parser for every common format)

- **`UniversalParser`** -- a single drop-in parser that handles every
  common document format with sensible defaults and graceful
  degradation when optional deps are missing. Built-in handlers for:
  - **Plain text & code**: ``.txt``, ``.md``, ``.markdown``, ``.rst``,
    ``.log``, ``.org``, plus ~30 source-code extensions
    (``.py``, ``.js``, ``.ts``, ``.go``, ``.rs``, ``.java``, ``.c``,
    ``.cpp``, ``.cs``, ``.rb``, ``.php``, ``.swift``, ``.sh``,
    ``.sql``, ``.r``, ``.lua``, ``.dart``, ``.clj``, ``.ex``,
    ``.dockerfile``, ``.tf``, ...) tagged with detected language.
  - **Structured data**: ``.csv`` / ``.tsv`` (Polars), ``.json`` /
    ``.jsonl`` / ``.ndjson``, ``.yaml`` / ``.yml``, ``.toml``
    (stdlib ``tomllib``), ``.xml`` (stdlib ``xml.etree``).
  - **Web**: ``.html`` / ``.htm`` (BeautifulSoup preferred, stdlib
    fallback if absent).
  - **Office** (lazy-imported with friendly errors): ``.pdf``
    (PyMuPDF), ``.docx`` (``docx2txt``), ``.pptx``
    (``python-pptx``), ``.xlsx`` (``openpyxl``).
  - **Books / publishing**: ``.epub`` (``ebooklib``), ``.rtf``
    (``striprtf``).
  - **Anything else**: best-effort UTF-8 / latin-1 decode tagged
    ``handler=fallback``. Toggle ``strict_unknown=True`` to fail
    loudly on unknown extensions instead.
- **BYOP at the handler level.** ``parser.register_handler(".pdf",
  MyOcrHandler())`` swaps a single extension's handler without
  losing the rest. Subclass ``UniversalParser`` for radical
  customisation; subclass ``BaseParser`` directly if you'd rather
  start from scratch.
- **`HandlerResult`** dataclass + **`ExtensionHandler`** structural
  Protocol expose the handler contract for end users.
- **`AutoParser`** now appends a ``UniversalParser()`` to its default
  chain (controllable via ``use_universal_fallback=True/False``) so
  every file extension gets handled out of the box.
- New **``[universal]``** optional extra bundles the lightweight
  Office / books / web handlers (~25 MB total: PyMuPDF, docx2txt,
  python-pptx, openpyxl, beautifulsoup4, ebooklib, striprtf).
- Top-level re-export: ``from lake4rag import UniversalParser``.
- 42 new tests covering every shipped handler, custom-handler
  registration, BYOP override paths, strict / lenient modes,
  ``AutoParser`` integration, and the ``ExtensionHandler``
  protocol. Total test count is now **434**.

### Added -- Bilingual documentation + test suite expansion

- **Bilingual docs (EN + VI).** ``mkdocs-static-i18n`` plugin
  configured with English (default) + Vietnamese (Tiếng Việt). Eight
  key user-facing pages translated:
  - ``docs/index.vi.md``
  - ``docs/getting-started/quickstart.vi.md`` +
    ``concepts.vi.md``
  - ``docs/architecture/medallion.vi.md`` +
    ``storage-internals.vi.md`` +
    ``enterprise-hardening.vi.md``
  - ``docs/modules/native_lake.vi.md``
  - Root ``README.vi.md`` (full translation with language switcher
    in both READMEs).
- **Full-stack integration tests** (``test_full_stack_integration.py``):
  exercise every defense + every storage optimisation + multi-sink
  fan-out + YAML config round-trip simultaneously.
- **Examples smoke tests** (``test_examples_smoke.py``): every
  example in ``examples/`` is import-validated; self-contained
  examples are executed in a subprocess and asserted to exit 0.
- **Negative-path tests** (``test_negative_paths.py``): malformed
  YAML, unknown chunker / embedder / sink aliases, missing
  storage URI, sink contract violations (missing search /
  delete_by_filter), wrong-shape parser output, embedder returning
  the wrong vector count.
- **Coverage threshold**: ``fail_under = 80`` on core engine
  (sinks for external services + heavy ML embedders excluded).
  Achieved **82.48 %** on the core surface across **399 tests**.

### Added -- Low-level Parquet storage optimisation

- **`VectorStorageConfig`** dataclass + helpers
  (``cast_vector_for_storage`` / ``cast_vector_from_storage``).
  Three knobs:
  - ``use_fixed_size_list`` (default True): cast Polars
    ``List<Float32>`` to ``Array<Float32, dim>`` (Arrow
    ``FixedSizeList``) before writing Parquet.
  - ``storage_dtype``: ``"float32"`` (default), ``"float16"``, or
    ``"bfloat16"``. Downcast via NumPy round-trip; halves on-disk
    size for typical embedding corpora at < 0.5 % MTEB recall loss.
  - ``cast_back_on_read``: read path returns ``List<Float32>`` so
    downstream code (embedders / sinks) doesn't have to handle the
    new dtype.
- **Z-Ordering** in ``MaintenanceConfig.z_order_columns``
  (defaults: ``Bronze=["doc_id"]``, ``Silver`` /
  ``Gold=["doc_id","content_hash"]``).
  ``DeltaLakeStorage.optimize()`` now accepts a ``z_order=`` arg and
  calls ``dt.optimize.z_order(...)`` instead of plain
  ``compact()``. The ``MaintenanceRunner`` automatically picks the
  configured Z-Order columns per layer.
- **Tombstone-aware CDF reads.** ``BaseStorage.iter_changes()`` now
  accepts a ``columns=`` projection that pushes down to
  ``dt.load_cdf(columns=...)``. Pass ``columns=[key]`` to skip the
  heavy ``vector`` column when sync workloads are delete-dominated;
  saves ``dim × 4 bytes × n_deletes`` of network traffic.
- **Pipeline integration.** ``RAGPipeline(vector_storage=...)``
  forwards the config to the underlying ``DeltaLakeStorage``.
- ``_dtype_compatible`` now treats ``Array<T>`` as compatible with
  ``List<T>`` so the schema validator accepts both encodings.

### Added -- Enterprise hardening (5 fatal-risk defenses)

- **OOM defense.** ``RAGPipeline(streaming_batch_size=N)`` processes
  the discovered source items in fixed-size rounds, bounding RAM
  regardless of corpus size. ``DeltaLakeStorage.scan(layer)`` returns
  a ``pl.LazyFrame`` powered by ``pyarrow.dataset`` for streaming
  reads of huge tables.
- **Auto-compaction.** New ``MaintenanceConfig`` /
  ``MaintenanceRunner`` combo runs ``OPTIMIZE`` (bin-packing) and
  optional ``VACUUM`` after every sync when the layer's file count
  exceeds the threshold. ``DeltaLakeStorage.optimize()`` /
  ``vacuum()`` / ``count_files()`` are now real implementations
  rather than no-ops.
- **Dead Letter Queue.** Parser failures are isolated and written to
  a ``quarantine`` Delta table with full forensics (URI, parser,
  exception type, message, **stack trace**). ``SyncReport`` now
  reports ``quarantined`` count.
  ``RAGPipeline.list_quarantine()`` and
  ``RAGPipeline.requeue_quarantine([uris...])`` let operators inspect
  and re-attempt failed files. New ``StorageLayer.QUARANTINE``
  enum value + ``QUARANTINE_SCHEMA``.
- **Sink-side watermark.** New optional ``BaseSink.read_watermark()``
  / ``write_watermark(version)`` methods. Implemented for every
  shipped sink: ``InMemorySink`` and ``NativeLakeSink`` use an
  in-process attribute; ``PgVectorSink`` / ``MongoVectorSink`` /
  ``MilvusSink`` use a tiny ``lake4rag_meta`` table or collection;
  ``QdrantSink`` uses a sibling collection; ``PineconeSink`` uses a
  sentinel vector in the ``__lake4rag_meta__`` namespace. The
  pipeline now persists the watermark in **both** the sink and the
  storage-side checkpoint for redundancy and prefers the sink-side
  value on read -- so a sink crash mid-batch is fully recoverable.
- **Abbreviation-aware sentence tokenizer.**
  ``SentenceChunker(sent_tokenize="abbrev_aware")`` recognises 80+
  common English + Vietnamese abbreviations (Dr., Mr., U.S.A.,
  Inc., Ph.D., T.N.H.H., TS., GS., TP., Q., P., ...) so messy
  real-world text doesn't get shredded into nonsense fragments.
  Custom abbreviations supported via ``extra_abbreviations``.

### Previously added (this release)
- **`NativeLakeSink`** -- vector search **directly on the Gold Delta
  table** with no external vector database. Two engines:
  `BruteForceEngine` (NumPy SIMD, exact KNN) for corpora below
  ~1M vectors, and `HNSWEngine` (USearch, approximate KNN, optional
  `lake4rag[native_lake]` extra) for billion-scale corpora.
  Both engines support metadata filters (Polars-vectorised over Gold)
  and persist a **Shadow Index** to ``<storage_uri>/_index/`` so cold
  starts skip the rebuild.
- High-level `RAGPipeline.search(query, top_k, filter, sink)` API:
  embeds a string query (or accepts a pre-computed vector) and
  delegates to the configured sink. Pipelines that include a
  storage-aware sink (currently `NativeLakeSink`) get the storage
  backend auto-injected via `set_storage()`.
- `SearchEngine` ABC + `build_filter_mask` helper under
  `lake4rag.sinks._native` for users who want to embed Lake4Rag's
  search engines into their own code.
- Functional, conformance, property-based and benchmark tests for
  both engines and `NativeLakeSink` (in-memory + pipeline-integrated
  modes, filter, persistence, cold start, top-k correctness vs
  NumPy ground truth).

## [0.1.0] - 2026-05-15

Initial public release of Lake4Rag.

### Added
- **Pipeline orchestrator** (`lake4rag.pipeline.RAGPipeline`) with the
  fluent builder API (`with_parser`, `with_processor`, `with_embedder`,
  `with_sink`) and the high-level `run_incremental_sync()` entry point.
- **Medallion storage layer** (`lake4rag.storage.DeltaLakeStorage`) backed
  by `delta-rs` (`deltalake`), no JVM required. Bronze / Silver / Gold
  tables are created and managed automatically under a single
  `storage_uri`.
- **Ingestor module** (`lake4rag.ingestor.FileSystemIngestor`) with
  content-hash deduplication so re-crawled files do not re-trigger work.
- **Parser module** with the **Bring Your Own Parser** (BYOP) contract
  (`BaseParser`) and two lightweight default implementations:
  `SimpleTextParser` (txt / md) and `FastPDFParser` (PyMuPDF, optional
  extra).
- **Processor module** (`lake4rag.processors.PolarsProcessor`) with three
  vectorized chunking strategies: `recursive`, `token`, and `semantic`
  (paragraph-based).
- **Embedder module** with `BaseEmbedder` (handles batching, exponential
  backoff and rate-limit retries via `tenacity`), plus
  `VoyageEmbedder`, `OpenAIEmbedder`, and a deterministic `HashEmbedder`
  for tests.
- **Sinks** for the most common vector databases:
  `PgVectorSink`, `MongoVectorSink`, `QdrantSink`, `MilvusSink`,
  `PineconeSink`, and the in-process `InMemorySink`.
- **Incremental sync** powered by Delta Change Data Feed: only changed
  chunks are upserted / deleted in the destination sink. Per-sink
  watermark stored under `_checkpoints/`.
- **Configuration** via Python builder calls or YAML
  (`lake4rag run --config pipeline.yaml`), with `${ENV}` interpolation.
- **Documentation site** built with MkDocs Material, including
  architecture, module guides, and an auto-generated API reference.
- **Apache 2.0** licensing, `NOTICE` attribution file, and per-file
  license headers.
- **Continuous integration** via GitHub Actions: lint (ruff), type-check
  (mypy), unit tests on Python 3.10 / 3.11 / 3.12, docs build.

### Known limitations
- Apache Iceberg backend is on the roadmap but not yet implemented.
- The Voyage / OpenAI embedders are synchronous; a fully async path is
  planned for 0.2.

[Unreleased]: https://github.com/lake4rag/lake4rag/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/lake4rag/lake4rag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lake4rag/lake4rag/releases/tag/v0.1.0
