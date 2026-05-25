# Guide: configuring a pipeline with YAML

You can describe an entire Lake4Rag pipeline declaratively. This is great for:

- Keeping pipeline definitions in source control alongside their code.
- Letting non-Python ops people tweak chunk size / batch size without touching code.
- Running the same logical pipeline across dev / staging / prod with environment-specific values.

## Minimal example

```yaml
# pipeline.yaml
storage:
  uri: "file:///tmp/lake4rag-demo"

embedder:
  type: hash      # use HashEmbedder for offline / test runs

sink:
  type: inmemory
```

Run it:

```bash
lake4rag run --config pipeline.yaml --source ./my_notes/
```

That is the full minimum: just `storage`, `embedder`, and `sink`. Everything else has sensible defaults.

## Full example (production-shaped)

```yaml
# pipeline.yaml
storage:
  uri: "abfss://rag-lakehouse@datalake.dfs.core.windows.net/"
  format: "delta"
  options:
    azure_tenant_id:     "${AZ_TENANT_ID}"
    azure_client_id:     "${AZ_CLIENT_ID}"
    azure_client_secret: "${AZ_CLIENT_SECRET}"

ingestor:
  type: filesystem
  source: "abfss://rag-input@datalake.dfs.core.windows.net/2026/05/"
  options:
    include: ["*.pdf"]
    recursive: true

parser:
  type: fast_pdf
  options:
    skip_blank_pages: true

processor:
  type: polars
  chunk_size: 512
  chunk_overlap: 50
  strategy: recursive

embedder:
  type: voyage
  model: voyage-2
  batch_size: 128
  max_retries: 5

sink:
  type: mongodb
  options:
    connection_string: "${MONGO_URI}"
    database: rag
    collection: legal_docs
    index_name: vector_index
```

```bash
export AZ_TENANT_ID=... AZ_CLIENT_ID=... AZ_CLIENT_SECRET=...
export VOYAGE_API_KEY=... MONGO_URI=mongodb+srv://...

lake4rag run --config pipeline.yaml
```

`${ENV}` placeholders are interpolated at load time, so secrets stay out of source control.

## Schema reference

The full schema is enforced by [Pydantic](https://docs.pydantic.dev/) -- unknown top-level keys are rejected so typos surface early.

| Section | Required | Notes |
|---|---|---|
| `storage` | yes | `uri` (required), `format: "delta"`, `options: {...}` forwarded to `DeltaLakeStorage`. |
| `ingestor` | no | Defaults to `FileSystemIngestor()`. `source` here is a default; `--source` on the CLI overrides it. |
| `parser` | no | Defaults to `AutoParser` (`SimpleTextParser` + `FastPDFParser` if installed). Set `type` to a built-in name or a dotted path. |
| `processor` | no | Defaults to `PolarsProcessor(chunk_size=512, chunk_overlap=50, strategy="recursive")`. |
| `embedder` | yes | `type` is required (`voyage` / `openai` / `hash` / dotted path). |
| `sink` | yes | `type` is required (`pgvector` / `mongodb` / `qdrant` / `milvus` / `pinecone` / `inmemory` / dotted path). |

## Plugging in custom classes

Use a dotted path:

```yaml
parser:
  type: my_project.parsers.docling_parser.DoclingParser
  options:
    ocr_fallback: true

sink:
  type: my_project.sinks.weaviate_sink.WeaviateSink
  options:
    url: "https://my-cluster.weaviate.network"
    api_key: "${WEAVIATE_API_KEY}"
```

Lake4Rag will `importlib.import_module(...)` the module and instantiate the class with `**options`.

## Building from YAML in Python

If you'd rather build the pipeline in Python but still load some knobs from YAML:

```python
from lake4rag.config import PipelineConfig
from lake4rag.pipeline import RAGPipeline

cfg = PipelineConfig.from_yaml("pipeline.yaml")
pipeline = RAGPipeline.from_config(cfg)
report = pipeline.run_incremental_sync(source="./extra/")
```

## Tips

- **Per-environment YAMLs**: keep `pipeline.dev.yaml`, `pipeline.staging.yaml`, `pipeline.prod.yaml` and choose at deploy time. They differ only in `storage.uri` and credentials.
- **Lint your YAML in CI**: `python -c "from lake4rag.config import PipelineConfig; PipelineConfig.from_yaml('pipeline.yaml')"` will fail fast on schema drift.
- **Pin the embedding model in YAML**: this is a versioning lever. Bumping `embedder.model` triggers re-embedding because Gold's `model` column is part of the row.
