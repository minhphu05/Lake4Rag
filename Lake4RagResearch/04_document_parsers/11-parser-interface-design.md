# BaseParser ABC — Lake4Rag's "Bring Your Own Parser" Design

> This document is the **contract** between Lake4Rag and the document
> parsing world. It freezes the public ABC, the canonical output schema,
> the dispatcher pattern, and the recommended-defaults policy. Every
> shipped parser (`SimpleTextParser`, `FastPDFParser`, `MarkItDownParser`,
> ...) and every user-written parser must conform to it.

---

## 1. Design Goals

| Goal | What it means in practice |
|------|---------------------------|
| **Tiny core** | `pip install lake4rag` pulls in **zero** PDF / OCR / ML deps |
| **No license surprises** | The default install path is **100% Apache-2.0 / MIT** |
| **Pluggable** | Adding a new parser = subclass + register; **no PR to Lake4Rag** required |
| **One schema everywhere** | All parsers return the same Polars DataFrame shape |
| **Polars-native** | Output is a `pl.DataFrame`, not a list of dicts; downstream stages stay vectorised |
| **Sync + Async** | Both modes supported; sync is the default for simplicity |
| **Honest failures** | Missing optional deps raise `ImportError` with an `pip install` hint |

These goals translate into the BYOP principle: **Lake4Rag does not ship
heavy parsing logic; it ships a contract.**

---

## 2. The Canonical Schema

Every parser returns a Polars DataFrame with three columns:

```python
PARSER_OUTPUT_SCHEMA = {
    "doc_id":   pl.Utf8,   # unique identifier; usually the file path or content hash
    "raw_text": pl.Utf8,   # extracted text (Markdown preferred, plain text accepted)
    "metadata": pl.Utf8,   # JSON-encoded dict (Struct also accepted; see below)
}
```

`metadata` carries three required keys plus any parser-specific extras:

```python
PARSER_METADATA_REQUIRED = ("parser", "source_path", "content_type")
```

| Key | Type | Example | Why |
|-----|------|---------|-----|
| `parser`        | str | `"markitdown"`             | Provenance: which parser produced this row |
| `source_path`   | str | `"/data/invoices/INV-1.pdf"` | Original URI / path |
| `content_type`  | str | `"application/pdf"`        | Standard MIME |
| (optional) `page_count` | int | 12 | Native to most parsers |
| (optional) `language`   | str | `"vi"` | Detected by some parsers |
| (optional) `engine_version` | str | `"docling==2.93.0"` | Reproducibility |
| (optional) any extra | any | … | Parser-specific |

The dispatcher / Bronze writer normalises Struct ↔ JSON-string at the
schema boundary so both forms are accepted.

### Why three columns and not five?

Lake4Rag stages compose like this:

```
Parser → Bronze (one row per document)
        → Chunker → Silver (one row per chunk)
        → Embedder → Gold (adds vector)
        → Sink → Vector DB / OLAP
```

Bronze adds the *operational* fields (`source_uri`, `content_hash`,
`ingested_at`, `parser_name`) at write time, so parsers don't need to
populate them. This keeps the parser API minimal and matches the
"Bronze enrichment" pattern from Medallion architectures.

---

## 3. The Public ABC (canonical implementation)

```python
# lake4rag/parsers/base.py
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import polars as pl
from lake4rag.utils.schemas import PARSER_OUTPUT_SCHEMA, validate_schema


class BaseParser(ABC):
    """Abstract base class for every Lake4Rag document parser.

    Concrete subclasses MUST:
      * implement :meth:`parse`,
      * return a DataFrame conforming to :attr:`OUTPUT_SCHEMA`,
      * populate the three required metadata keys
        (``parser``, ``source_path``, ``content_type``).

    They MAY:
      * override :meth:`supports` for richer dispatch logic
        (file magic numbers, MIME sniffing, etc.),
      * implement :meth:`aparse` for native async support.
    """

    name: str = "base"

    OUTPUT_SCHEMA: ClassVar[dict[str, pl.DataType]] = PARSER_OUTPUT_SCHEMA

    @abstractmethod
    def parse(self, file_path: str) -> pl.DataFrame:
        """Read a file (or URI) and return a parsed DataFrame.

        Args:
            file_path: Local filesystem path or a URI the concrete
                subclass understands (e.g. ``s3://...``, ``https://...``).

        Returns:
            A Polars DataFrame with the canonical schema.
        """

    def supports(self, file_path: str) -> bool:
        """Whether this parser claims ``file_path``.

        Default: True. Override to do magic-number / extension dispatch.
        Used by :class:`AutoParser` and any user-written dispatcher.
        """
        return True

    async def aparse(self, file_path: str) -> pl.DataFrame:
        """Async variant. Default impl runs :meth:`parse` in a thread."""
        import asyncio
        return await asyncio.to_thread(self.parse, file_path)

    @staticmethod
    def _encode_meta(meta: dict[str, Any] | None) -> str:
        """Serialise a metadata dict to canonical JSON."""
        if not meta:
            return "{}"
        return json.dumps(meta, sort_keys=True, default=str, ensure_ascii=False)

    def _validate(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate and project a returned DataFrame."""
        validate_schema(df, self.OUTPUT_SCHEMA, where=f"parser:{self.name}")
        return df.select(list(self.OUTPUT_SCHEMA.keys()))
```

This is exactly what Lake4Rag ships in `lake4rag.parsers.base` today.

---

## 4. Default Parsers Lake4Rag SHOULD Ship

The recommendation, derived from the comparison matrix in
`10-comparison-matrix.md`:

### A. Hard-coded core (always present, zero deps)

| Parser | Module | Why |
|--------|--------|-----|
| `SimpleTextParser` | `lake4rag.parsers.text` | `.txt`, `.md`, `.rst`, `.log`. Pure stdlib |
| `AutoParser`       | `lake4rag.parsers.auto` | Dispatches by extension to whichever parsers are installed |

### B. Recommended default (via the `default` extra)

| Parser | Extra | Why |
|--------|-------|-----|
| `MarkItDownParser` | `lake4rag[default]` ⊃ `markitdown[pdf,docx,pptx,xlsx,outlook]` | Apache-friendly (MIT), tiny (~75 MB), Markdown output, broad coverage |

### C. Power-user opt-ins (explicit extras)

| Parser | Extra | Notes |
|--------|-------|-------|
| `FastPDFParser` (PyMuPDF) | `lake4rag[pdf]` | **AGPL warning required** in docs |
| `PdfPlumberParser` | `lake4rag[pdfplumber]` | MIT; pure Python; specialises in tables |
| `PypdfiumPDFParser` | `lake4rag[pdf-apache]` | BSD/Apache; alternative for license-sensitive shops |
| `DoclingParser` | `lake4rag[docling]` | Layout-aware, formulas, tables; ~3 GB |
| `UnstructuredParser` | `lake4rag[unstructured]` | Element-level granularity |
| `MarkItDownParser` (full) | `lake4rag[markitdown-all]` | Adds Whisper for audio |
| `TikaParser` | `lake4rag[tika]` | Requires running Tika server |
| `LlamaParseParser` | `lake4rag[llamaparse]` | Cloud, paid |
| `TextractParser` | `lake4rag[textract]` | AWS cloud |
| `AzureDocIntelligenceParser` | `lake4rag[azure-docintel]` | Azure cloud, **Vietnamese OCR** |

### D. Why MarkItDown over PyMuPDF for the default

| Criterion | MarkItDown | PyMuPDF |
|-----------|:----------:|:-------:|
| License compatible with Apache 2.0 | YES (MIT) | NO (AGPL) |
| Out-of-the-box breadth (PDF + Office + HTML) | YES | NO (PDF only) |
| Output format friendly to chunkers / LLMs | YES (Markdown) | plain text |
| Install size with practical extras | ~75 MB | ~30 MB |
| PDF text speed | 25 pages/s | 217 pages/s |

PyMuPDF wins only on PDF speed, which can be recovered by users who
explicitly opt into `lake4rag[pdf]` and accept AGPL.

---

## 5. Custom Parser Examples

### Example 1 — Docling (layout-aware, MIT)

```python
from pathlib import Path
import polars as pl
from lake4rag.parsers import BaseParser

class DoclingParser(BaseParser):
    name = "docling"
    SUPPORTED = {".pdf", ".docx", ".pptx", ".html", ".png", ".jpg"}

    def __init__(self, *, ocr: bool = True, table_mode: str = "accurate") -> None:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption
        from docling.datamodel.base_models import InputFormat

        opts = PdfPipelineOptions()
        opts.do_ocr = ocr
        opts.table_structure_options.mode = table_mode
        self._conv = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        result = self._conv.convert(str(path))
        md = result.document.export_to_markdown()
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "application/pdf",
            "page_count": getattr(result.document, "num_pages", None),
            "engine_version": "docling==2.93.0",
        }
        return self._validate(pl.DataFrame(
            {"doc_id": [str(path)], "raw_text": [md],
             "metadata": [self._encode_meta(meta)]},
            schema=self.OUTPUT_SCHEMA,
        ))
```

### Example 2 — AWS Textract (cloud, English forms / receipts)

```python
import os
from pathlib import Path
import polars as pl
import boto3
from lake4rag.parsers import BaseParser

class TextractParser(BaseParser):
    name = "textract"

    def __init__(self, *, region_name: str | None = None,
                 features: list[str] | None = None) -> None:
        self._client = boto3.client(
            "textract",
            region_name=region_name or os.environ.get("AWS_REGION"),
        )
        self.features = features or []

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        with path.open("rb") as fh:
            payload = fh.read()
        if self.features:
            resp = self._client.analyze_document(
                Document={"Bytes": payload}, FeatureTypes=self.features
            )
        else:
            resp = self._client.detect_document_text(Document={"Bytes": payload})
        text = "\n".join(b["Text"] for b in resp["Blocks"] if b["BlockType"] == "LINE")
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "application/pdf",
            "engine": "aws-textract",
            "feature_types": self.features,
            "block_count": len(resp.get("Blocks", [])),
        }
        return self._validate(pl.DataFrame(
            {"doc_id": [str(path)], "raw_text": [text],
             "metadata": [self._encode_meta(meta)]},
            schema=self.OUTPUT_SCHEMA,
        ))
```

### Example 3 — Custom LLM-based parser (anything goes)

```python
from openai import OpenAI
import base64, json, polars as pl
from pathlib import Path
from lake4rag.parsers import BaseParser

class GPT4oParser(BaseParser):
    """Use a vision LLM as a parser. Slow + expensive but unbeatable on
    truly weird documents (handwritten, photographed, multilingual)."""

    name = "gpt4o_vision"

    def __init__(self, *, model: str = "gpt-4o-mini") -> None:
        self._client = OpenAI()
        self._model = model

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        b64 = base64.b64encode(path.read_bytes()).decode()
        url = f"data:image/png;base64,{b64}"
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this document to Markdown."},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }],
        )
        text = resp.choices[0].message.content or ""
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "image/png",
            "model": self._model,
            "tokens": resp.usage.total_tokens,
        }
        return self._validate(pl.DataFrame(
            {"doc_id": [str(path)], "raw_text": [text],
             "metadata": [self._encode_meta(meta)]},
            schema=self.OUTPUT_SCHEMA,
        ))
```

This is what BYOP looks like in practice: **users write ~30 lines and
they're done**. The framework never imports `openai`, never imports
`docling`, never imports `boto3`.

---

## 6. The Multi-Parser Dispatcher (`AutoParser`)

```python
from __future__ import annotations

import polars as pl
from lake4rag.parsers.base import BaseParser
from lake4rag.parsers.text import SimpleTextParser
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


class AutoParser(BaseParser):
    """Pick a parser per file based on the first ``supports()`` match.

    Args:
        parsers: Ordered list of parsers to try.
                 Defaults to ``[SimpleTextParser(), FastPDFParser()]``
                 if PyMuPDF is installed, otherwise just text.
        skip_unsupported: If True, files no parser claims yield an empty
                          DataFrame and a warning. If False, raise.
    """

    name = "auto"

    def __init__(
        self,
        parsers: list[BaseParser] | None = None,
        *,
        skip_unsupported: bool = True,
    ) -> None:
        if parsers is None:
            parsers = [SimpleTextParser()]
            try:
                from lake4rag.parsers.markitdown import MarkItDownParser
                parsers.append(MarkItDownParser())
            except ImportError:
                logger.debug("MarkItDown not installed; skipping.")
            try:
                from lake4rag.parsers.pdf import FastPDFParser
                parsers.append(FastPDFParser())
            except ImportError:
                logger.debug("PyMuPDF not installed; AutoParser will skip PDFs.")
        self._parsers = parsers
        self._skip_unsupported = skip_unsupported

    def parse(self, file_path: str) -> pl.DataFrame:
        for p in self._parsers:
            if p.supports(file_path):
                logger.info("AutoParser: %s -> %s", file_path, p.name)
                return p.parse(file_path)

        msg = f"No parser registered for {file_path!r}."
        if self._skip_unsupported:
            logger.warning("%s -- skipping.", msg)
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)
        raise ValueError(msg)
```

### Example: build a custom dispatch chain

```python
from lake4rag.parsers import AutoParser, SimpleTextParser
from lake4rag.parsers.contrib.docling import DoclingParser
from lake4rag.parsers.contrib.azure_docintel import AzureDocIntelligenceParser

parser = AutoParser(parsers=[
    SimpleTextParser(),                                # txt/md
    AzureDocIntelligenceParser(model_id="prebuilt-layout"),  # PDFs in Vietnamese
    DoclingParser(),                                   # everything else
])

bronze = parser.parse("hop_dong.pdf")
```

---

## 7. Async Parsing Support

The default `aparse` falls back to a worker thread, which is *fine* for
I/O-bound parsers (everything cloud-based) and *bad* for CPU-bound
parsers (Docling, Tika). CPU-bound parsers should override `aparse` to
use a process pool:

```python
import asyncio
import concurrent.futures
import polars as pl
from lake4rag.parsers.base import BaseParser

_PROCESS_POOL = concurrent.futures.ProcessPoolExecutor(max_workers=4)

class CPUBoundParser(BaseParser):
    async def aparse(self, file_path: str) -> pl.DataFrame:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_PROCESS_POOL, self.parse, file_path)
```

Native-async parsers (Azure, LlamaParse) should implement `aparse`
*directly* using their respective async clients. Example with the
LlamaParse async SDK:

```python
from llama_cloud.client import AsyncLlamaCloud
from lake4rag.parsers.contrib.llamaparse import LlamaParseParser

class AsyncLlamaParseParser(LlamaParseParser):
    async def aparse(self, file_path: str) -> pl.DataFrame:
        client = AsyncLlamaCloud()
        job = await client.parse.create_job(input_files=[file_path])
        result = await client.parse.wait_for_job(job.id)
        return self._build_df(file_path, result.markdown, result)
```

### Pipeline batch async

The pipeline layer (`lake4rag.pipeline.Pipeline`) calls `aparse` in
parallel via `asyncio.gather`, with a configurable concurrency limit:

```python
import asyncio

async def parse_many(paths: list[str], parser, *, concurrency: int = 8):
    sem = asyncio.Semaphore(concurrency)

    async def one(p: str):
        async with sem:
            return await parser.aparse(p)

    return await asyncio.gather(*[one(p) for p in paths])
```

For the cloud parsers this is the recommended way to ingest large
corpora — Azure DocIntel and Textract handle 50+ concurrent requests
comfortably.

---

## 8. Validation & Schema Helpers

The schema module provides helpers every parser uses indirectly:

```python
from lake4rag.utils.schemas import (
    PARSER_OUTPUT_SCHEMA,
    PARSER_METADATA_REQUIRED,
    validate_parser_output,
    normalise_metadata_to_json,
    merge_metadata,
)
```

`validate_parser_output(df)` raises `SchemaError` if:

- A required column is missing.
- `metadata` is a Struct missing one of `parser`, `source_path`,
  `content_type`.

`normalise_metadata_to_json(df)` converts a Struct metadata column to
its JSON-string form so the on-disk Bronze table has a stable
`pl.Utf8` shape regardless of which parser produced the rows.

`merge_metadata(base, extra)` is a small helper for parsers that want
to layer instance-level config (e.g. `engine_version`) onto per-call
metadata (`page_count`).

---

## 9. Registry Pattern (for config-driven pipelines)

Lake4Rag also exposes a parser registry so YAML / TOML configs can
reference parsers by name:

```python
# lake4rag/parsers/registry.py
from typing import Type
from lake4rag.parsers.base import BaseParser
from lake4rag.parsers.text import SimpleTextParser

_REGISTRY: dict[str, Type[BaseParser]] = {
    "simple_text": SimpleTextParser,
}

def register(name: str, parser_cls: Type[BaseParser]) -> None:
    if name in _REGISTRY:
        raise ValueError(f"Parser {name!r} already registered")
    _REGISTRY[name] = parser_cls

def get(name: str) -> Type[BaseParser]:
    return _REGISTRY[name]
```

Users can register their own parser:

```python
from lake4rag.parsers.registry import register
from my_app.parsers import VietnameseLegalParser

register("legal_vi", VietnameseLegalParser)
```

And then refer to it from a YAML pipeline:

```yaml
# pipeline.yaml
parser:
  type: legal_vi
  options:
    use_diacritic_normaliser: true
```

---

## 10. Error Conventions

| Failure | Raise | Message style |
|---------|-------|---------------|
| Optional dep missing | `ImportError` | `"X requires Y. Install: pip install 'lake4rag[Z]'"` |
| File missing | `FileNotFoundError` | Standard Python message |
| Unsupported file type | `ValueError` | `"No parser registered for 'foo.bar'"` |
| Parser internal error | `ParserError` (custom) | `"<parser>: <reason>"` |
| Cloud auth missing | `RuntimeError` | `"<parser> needs <ENV_VAR>"` |
| Schema mismatch | `SchemaError` | `"[parser:foo] DataFrame missing required columns"` |

A small `ParserError` subclass of `RuntimeError` lives in
`lake4rag.parsers.errors` so callers can catch parsing failures
distinct from infra problems.

---

## 11. Testing Conformance

`lake4rag.testing.conformance` provides a parametrised pytest suite that
any parser can run against itself:

```python
import pytest
from lake4rag.testing.conformance import ParserConformanceTests

class TestMyParser(ParserConformanceTests):
    @pytest.fixture
    def parser(self):
        from my_app.parsers import VietnameseLegalParser
        return VietnameseLegalParser()

    @pytest.fixture
    def sample_file(self, tmp_path):
        p = tmp_path / "sample.pdf"
        p.write_bytes(...)
        return str(p)
```

`ParserConformanceTests` checks:

- `parse()` returns a DataFrame with the canonical schema.
- `metadata` contains the three required keys.
- `aparse()` produces the same result as `parse()`.
- `supports()` returns a bool.
- Two consecutive calls produce identical content (idempotency).

This dramatically lowers the bar for community-contributed parsers.

---

## 12. Putting It All Together

A complete custom parser, conforming to every part of the contract
above, in **35 lines**:

```python
# my_app/parsers/markdown_links.py
from pathlib import Path
import re
import polars as pl
from lake4rag.parsers import BaseParser


class LinkExtractorParser(BaseParser):
    """A toy parser that returns one row per URL it finds in the file."""

    name = "link_extractor"
    URL_RE = re.compile(r"https?://\S+")

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in {".md", ".txt", ".html"}

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="replace")
        urls = self.URL_RE.findall(text)
        if not urls:
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        meta = self._encode_meta({
            "parser": self.name,
            "source_path": str(path),
            "content_type": "text/x-url-list",
            "n_urls": len(urls),
        })
        return self._validate(pl.DataFrame(
            {
                "doc_id":   [f"{path}::{i}" for i, _ in enumerate(urls)],
                "raw_text": urls,
                "metadata": [meta] * len(urls),
            },
            schema=self.OUTPUT_SCHEMA,
        ))
```

That's it. Drop it into the registry, write a chunker that just
returns `text` unchanged, send to your embedder of choice, and you have
a "URL-first RAG" pipeline.

---

## 13. Final Recommendation Recap

For Lake4Rag's own packaging:

```toml
[project]
dependencies = [
    "polars>=1.0",
    "pydantic>=2.0",
    "tenacity>=8.0",
    # NO PDF / OCR / ML deps in the core
]

[project.optional-dependencies]
default = ["markitdown[pdf,docx,pptx,xlsx,outlook]>=0.1.5,<0.2"]   # MIT, ~75 MB
pdf     = ["pymupdf>=1.26,<2.0"]                                    # AGPL — see docs
pdf-apache = ["pypdfium2>=5.0,<6.0", "pdfminer.six>=20240706"]      # BSD/Apache alt
pdfplumber = ["pdfplumber>=0.11.9,<0.12"]
docling = ["docling>=2.90,<3.0"]
unstructured = ["unstructured[md,docx,pptx]>=0.22,<1.0"]
markitdown-all = ["markitdown[all]>=0.1.5,<0.2"]
tika = ["tika-client>=0.11,<1.0"]
llamaparse = ["llama-cloud>=0.1,<1.0"]
textract = ["boto3>=1.34,<2.0"]
azure-docintel = ["azure-ai-documentintelligence>=1.0,<2.0", "azure-identity>=1.16,<2.0"]
```

Quickstart for a brand-new user:

```bash
pip install "lake4rag[default]"
```

```python
from lake4rag.parsers import AutoParser
parser = AutoParser()
df = parser.parse("invoices/INV-001.pdf")
print(df)
```

That works on PDFs, Office docs, HTML, EPUB, ZIP archives, Outlook
emails, and YouTube URLs — without any AGPL surprises and without
downloading PyTorch.

---

## 14. Sources

This design is informed by the per-parser research files
(`01-...md` … `09-...md`) and the existing Lake4Rag implementation in
`Lake4Rag/src/lake4rag/parsers/`. Key external references:

- Polars Schema docs — <https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.schema.html>
- Apache 2.0 vs AGPL compatibility — <https://www.apache.org/licenses/GPL-compatibility.html>
- BYOP (Bring Your Own X) pattern — Common to ML pipeline frameworks
  (LangChain, LlamaIndex) and DBT.
- Medallion architecture — Databricks
  <https://www.databricks.com/glossary/medallion-architecture>
