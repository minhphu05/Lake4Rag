# LlamaParse — LlamaIndex's Cloud Document Parser

> **TL;DR.** LlamaParse is the **best-in-class commercial cloud parser**
> for messy real-world PDFs (financial reports, scientific papers, scanned
> contracts). It is a paid SaaS API with a generous free tier (10 K credits
> / month). For Lake4Rag this is a textbook BYOP integration — Lake4Rag
> ships nothing for it; users pip-install `llama-cloud` and write a
> ~30-line custom parser.

- **Vendor**: LlamaIndex / LlamaCloud
- **Docs**: <https://developers.llamaindex.ai/llamaparse/>
- **Pricing**: <https://developers.llamaindex.ai/llamaparse/general/pricing/>
- **SDK**: `pip install llama-cloud` (Python + TypeScript) — replaces older
  `llama-cloud-services` / `llama-parse` packages
- **API auth**: `LLAMA_CLOUD_API_KEY` environment variable (get one at
  <https://cloud.llamaindex.ai/>)
- **License**: Closed-source SaaS; client SDK is MIT

---

## 1. What LlamaParse Does Well

LlamaParse was built specifically for the RAG use case. It is one of the
few parsers that meaningfully understands:

- **Multi-column journal articles** (with floating figures and footnotes).
- **Bank-statement-style tables** (no borders, varying column widths).
- **Forms with nested key-value pairs** (insurance claims, invoices).
- **Hand-drawn diagrams and chart legends** (via VLM mode).
- **Scanned documents in 50+ languages**, including CJK and Arabic.
- **Mathematical equations** (LaTeX export).
- **Code listings** with language detection and indentation preserved.

It is also **agentic**: in `agentic` and `agentic_plus` modes the service
runs a multi-pass LLM-based reasoning loop over each page, comparable to
what GPT-4o vision would produce but cheaper and tuned for documents.

---

## 2. Pricing (2026)

LlamaParse uses a **credit-based** model. Credit value:

> **$1.25 per 1 000 credits** in North America and Europe.

### Plans

| Plan       | Credits / mo | Price / mo | Pay-as-you-go |
|------------|-------------:|-----------:|---------------|
| Free       | 10 000       | $0         | No (returns 402 when exhausted) |
| Starter    | 40 000       | $50        | Yes |
| Pro        | 400 000      | $500       | Yes |
| Enterprise | custom       | custom     | Yes (volume discount) |

### Per-page costs (parse API v2)

| Tier            | Credits / page | Effective $ / 1 000 pages |
|-----------------|---------------:|--------------------------:|
| Fast            | 1              | $1.25 |
| Cost-effective  | 3              | $3.75 |
| Agentic         | 10             | $12.50 |
| Agentic Plus    | 45             | $56.25 |
| Layout extraction | +3 / page    | +$3.75 |
| Audio           | 3 / minute     | $3.75 / 1 000 min |

For comparison: AWS Textract Analyze (forms+tables) is **$15 / 1 000
pages**, Azure DocIntel layout is **about $10 / 1 000 pages**, so
LlamaParse's Agentic tier sits in the middle of the cloud market while
delivering notably better Markdown for downstream RAG.

---

## 3. Installation

```bash
pip install llama-cloud
# (older code may still use the deprecated `llama-parse` package)
```

The SDK is small (~5 MB), depends only on `httpx`, `pydantic`, and
`tenacity`. No native libraries; no PyTorch.

```bash
export LLAMA_CLOUD_API_KEY="llx-..."
```

---

## 4. Supported Input Formats

LlamaParse advertises **130+ formats**:

| Category | Examples |
|----------|----------|
| PDF      | `.pdf` (born-digital and scanned) |
| Office   | `.docx`, `.doc`, `.pptx`, `.ppt`, `.xlsx`, `.csv`, `.numbers`, `.pages`, `.key` |
| Web      | `.html`, `.xml` |
| eBooks   | `.epub` |
| Images   | `.png`, `.jpg`, `.tiff`, `.bmp`, `.webp`, `.heic` |
| Audio    | `.mp3`, `.wav`, `.m4a`, `.flac` (transcription) |
| Code     | `.py`, `.js`, `.ts`, `.go`, `.rs`, `.java` (limited) |
| Archive  | `.zip` (unpacked then re-parsed) |

For Lake4Rag the realistic formats are PDF, Office, EPUB, and HTML.

---

## 5. Output Format

LlamaParse returns either **plain text**, **Markdown** (default), or a
JSON `Document` model:

```python
from llama_cloud.client import LlamaCloud

client = LlamaCloud()  # uses LLAMA_CLOUD_API_KEY
job = client.parse.create_job(
    input_files=["bank-statement.pdf"],
    parser_options={
        "result_type": "markdown",
        "parse_mode": "agentic",
        "extract_layout": True,
        "language": "en",
    },
)
result = client.parse.wait_for_job(job.id)
md = result.markdown
docs = result.json["pages"]
```

For Lake4Rag the canonical output is the Markdown string per file.

---

## 6. Code Example: Lake4Rag LlamaParseParser

```python
from __future__ import annotations

import os
import time
from pathlib import Path

import polars as pl
from lake4rag.parsers.base import BaseParser


class LlamaParseParser(BaseParser):
    """Cloud parser via LlamaIndex LlamaCloud / LlamaParse."""

    name = "llama_parse"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        parse_mode: str = "balanced",
        result_type: str = "markdown",
        language: str = "en",
        timeout_s: float = 600.0,
    ) -> None:
        try:
            from llama_cloud.client import LlamaCloud
        except ImportError as e:
            raise ImportError(
                "LlamaParseParser requires `llama-cloud`. "
                "Install with: pip install 'lake4rag[llamaparse]'"
            ) from e

        api_key = api_key or os.environ.get("LLAMA_CLOUD_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LlamaParseParser needs LLAMA_CLOUD_API_KEY (or pass api_key=...)"
            )

        self._client = LlamaCloud(token=api_key)
        self.parse_mode = parse_mode
        self.result_type = result_type
        self.language = language
        self.timeout_s = timeout_s

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        job = self._client.parse.create_job(
            input_files=[str(path)],
            parser_options={
                "result_type": self.result_type,
                "parse_mode": self.parse_mode,
                "language": self.language,
                "extract_layout": True,
            },
        )

        start = time.monotonic()
        while True:
            status = self._client.parse.get_job(job.id).status
            if status == "SUCCESS":
                break
            if status in {"ERROR", "CANCELLED"}:
                raise RuntimeError(f"LlamaParse job {job.id} failed: {status}")
            if time.monotonic() - start > self.timeout_s:
                raise TimeoutError(f"LlamaParse job {job.id} timed out")
            time.sleep(2.0)

        result = self._client.parse.get_job_result(job.id)
        text = result.markdown if self.result_type == "markdown" else result.text

        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "application/pdf" if path.suffix.lower() == ".pdf" else "application/octet-stream",
            "engine": "llamaparse",
            "parse_mode": self.parse_mode,
            "result_type": self.result_type,
            "page_count": getattr(result, "page_count", None),
            "credits_used": getattr(result, "credits_used", None),
            "size_bytes": path.stat().st_size,
        }

        df = pl.DataFrame(
            {
                "doc_id": [str(path)],
                "raw_text": [text],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)
```

### Async batch variant

For high-throughput ingestion, batch documents and use the async client.
LlamaParse charges per page so async vs sync is a latency / concurrency
question, not a cost question.

```python
import asyncio
from llama_cloud.client import AsyncLlamaCloud

async def parse_many(paths: list[str]) -> list[str]:
    client = AsyncLlamaCloud()
    jobs = await asyncio.gather(*[
        client.parse.create_job(input_files=[p]) for p in paths
    ])
    results = await asyncio.gather(*[
        client.parse.wait_for_job(j.id) for j in jobs
    ])
    return [r.markdown for r in results]
```

---

## 7. Quality

LlamaParse is the highest-rated cloud parser for RAG in independent
benchmarks (e.g. opendataloader-bench, RAGAS-PDF). Reported by users:

| Document type           | Quality (1-5) |
|-------------------------|--------------:|
| Born-digital PDF        | 5 |
| Scanned invoice         | 5 (Agentic Plus) |
| Multi-column journal    | 5 |
| Bank statement table    | 5 |
| Hand-drawn diagram      | 4 |
| 100-page legal contract | 5 |
| PowerPoint slide deck   | 4 |

The `agentic_plus` mode in particular is the only thing on the market
that reliably converts a *messy scanned* invoice straight to clean
Markdown with extracted line items.

---

## 8. Privacy / Compliance

- LlamaParse processes documents **on LlamaIndex's servers**.
- Pro and Enterprise plans offer **zero-retention** mode (documents are
  destroyed after processing).
- HIPAA / SOC 2 attestations available on Enterprise.
- For air-gapped use cases LlamaParse is a non-starter; Lake4Rag should
  fall back to Docling.

---

## 9. When to Use LlamaParse

**Use it when**:

- Your documents are *hard* (scanned, multi-column, formula-heavy,
  table-heavy).
- You can send data to a US/EU cloud.
- You can pay per page (free tier suffices for prototypes).

**Skip it when**:

- You need on-prem or air-gapped deployment.
- You're cost-constrained at scale (Docling is free).
- You only have simple PDFs (PyMuPDF / pypdfium2 are 1000× cheaper).

---

## 10. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
llamaparse = ["llama-cloud>=0.1,<1.0", "tenacity>=8.0"]
```

Document the API-key requirement in the docstring and demonstrate cost
estimation:

```python
pages = 1000
mode_cost = {"fast": 1, "balanced": 3, "agentic": 10, "agentic_plus": 45}
credits = pages * mode_cost["balanced"]
usd = credits * 1.25 / 1000
print(f"Estimated cost: ${usd:.2f}")  # $3.75
```

---

## 11. Sources

1. Quickstart — <https://developers.llamaindex.ai/llamaparse/>
2. Pricing — <https://developers.llamaindex.ai/llamaparse/general/pricing/>
3. Billing — <https://developers.llamaindex.ai/llamaparse/general/billing/>
4. Parse v2 launch blog — <https://www.llamaindex.ai/blog/announcing-new-llamacloud-sdks-and-parse-api-v2>
5. SDK on PyPI — <https://pypi.org/project/llama-cloud/>
6. LlamaCloud dashboard — <https://cloud.llamaindex.ai/>
