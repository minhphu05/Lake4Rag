# Lake4Rag examples

Each script is self-contained and runnable. Most use `HashEmbedder` + `InMemorySink` so they execute fully offline -- no API keys, no Docker.

| File | What it shows | Extras needed |
|---|---|---|
| `01_quickstart_local.py` | Minimal end-to-end pipeline with local Delta Lake + InMemory sink. | (core only) |
| `02_yaml_config.py` | Same pipeline but driven by a YAML file. | (core only) |
| `03_custom_parser.py` | Implementing the BYOP contract. | (core only) |
| `04_pgvector_sink.py` | Real Voyage embedder + pgvector sink. | `lake4rag[voyage,pgvector]` + Postgres |
| `05_mongo_sink.py` | Real OpenAI embedder + MongoDB Atlas sink. | `lake4rag[openai,mongodb]` + Atlas |
| `06_qdrant_sink.py` | Self-hosted Qdrant + HashEmbedder. | `lake4rag[qdrant]` + local Qdrant |
| `07_multi_sink_fanout.py` | One Gold table feeding several sinks at once. | several extras |
| `08_native_lake_sink.py` | **Vector search directly on the Delta table** (no external DB). | (core) optional `lake4rag[native_lake]` for HNSW |

Configs used by the YAML examples live under `examples/configs/`.

## Running

```bash
pip install -e ".[dev]"          # from the repo root
python examples/01_quickstart_local.py
```

For the cloud / DB examples, set the corresponding env vars and start any required services first (see the docstring at the top of each script).
