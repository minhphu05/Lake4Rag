# Installation

Lake4Rag ships as a single Python wheel. Pick the extras that match your stack.

## Core install

```bash
pip install lake4rag
```

This pulls in:

- `polars` -- Rust-powered DataFrame engine.
- `deltalake` (a.k.a. `delta-rs`) -- native Delta Lake bindings, no JVM.
- `pyarrow`, `pydantic`, `tenacity`, `PyYAML`, `rich`.

That is it. You can already build a fully working pipeline with the `HashEmbedder` and `InMemorySink` for tests / demos.

## With a parser

| Extra | Pulls in | Use for |
|---|---|---|
| `lake4rag[pdf]` | `PyMuPDF` | Lightweight PDF text extraction. |
| `lake4rag[tokenizers]` | `tiktoken` | Token-based chunking. |

```bash
pip install "lake4rag[pdf,tokenizers]"
```

For heavier parsers (`docling`, `unstructured`, AWS Textract, ...) you bring your own dep -- see the [Custom parser guide](../guides/custom-parser.md). Lake4Rag stays slim.

## With an embedder

| Extra | Pulls in | Provider |
|---|---|---|
| `lake4rag[voyage]` | `voyageai` | [Voyage AI](https://www.voyageai.com/) |
| `lake4rag[openai]` | `openai` | [OpenAI](https://platform.openai.com) |

```bash
pip install "lake4rag[voyage]"
export VOYAGE_API_KEY=...
```

Other providers? Subclass `BaseEmbedder` -- it gives you batching, exponential backoff, and rate-limit-aware retries for free. See [Embedder module](../modules/embedder.md).

## With a sink

| Extra | Pulls in | Vector database |
|---|---|---|
| `lake4rag[pgvector]` | `psycopg`, `pgvector` | PostgreSQL + pgvector |
| `lake4rag[mongodb]` | `pymongo` | MongoDB Atlas Vector Search |
| `lake4rag[qdrant]` | `qdrant-client` | Qdrant |
| `lake4rag[milvus]` | `pymilvus` | Milvus |
| `lake4rag[pinecone]` | `pinecone-client` | Pinecone |

```bash
pip install "lake4rag[pgvector]"
```

## With cloud storage

| Extra | Pulls in | Use for |
|---|---|---|
| `lake4rag[azure]` | `azure-identity`, `azure-storage-blob` | ADLS Gen2 (`abfss://`) |
| `lake4rag[aws]` | `boto3` | S3 (`s3://`) |
| `lake4rag[gcs]` | `google-cloud-storage` | GCS (`gs://`) |

For self-hosted MinIO use the AWS extra and point it at the MinIO endpoint via `storage_options`.

## Everything

```bash
pip install "lake4rag[all]"
```

## Supported Python versions

Lake4Rag supports **Python 3.10, 3.11, and 3.12** on Linux, macOS, and Windows. CI runs the full matrix on every PR.

## Verifying the install

```bash
lake4rag info
```

You should see something like:

```text
lake4rag 0.1.0

  [ok]  pdf (PyMuPDF)
  [--]  tokenizers (tiktoken)
  [ok]  voyage
  [--]  openai
  ...
```

`[ok]` means the extra is installed; `[--]` means it is not. The core pipeline works either way -- you only need the extras you actually use.
