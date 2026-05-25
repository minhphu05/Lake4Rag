# IBM Docling — Layout-Aware, AI-Powered, Apache 2.0

> **TL;DR.** Docling is the **gold-standard open-source document
> understanding stack** in 2026: MIT-licensed, IBM-backed, multi-format,
> layout-aware, table- and formula-aware, with Markdown / JSON / DocLang
> output. The trade-off is weight: it pulls in PyTorch + Transformers and
> downloads several hundred MB of model weights on first run. Perfect as a
> **user-installed** Lake4Rag parser; absolutely *not* for the core install.

- **Project**: <https://github.com/docling-project/docling>
- **Models**: <https://github.com/docling-project/docling-ibm-models>
- **PyPI**: <https://pypi.org/project/docling/>
- **Latest version**: **2.93.0** (released 2026-05-05)
- **License**: **MIT** (the docling package); models are MIT or Apache 2.0
- **Python**: 3.10 – 3.13
- **Hardware**: CPU works; CUDA / MPS strongly recommended

> Note: the IBM-published model weights (Granite-Docling, layout, table)
> are individually licensed; check each `model_card.md`. As of 2026 all
> first-party Docling models are released under permissive licenses
> (Apache 2.0 / MIT / CDLA-Permissive 2.0).

---

## 1. Why Docling Exists

Docling was open-sourced by IBM Research in late 2024 to give the
RAG community a high-quality, reproducible, **fully open** document
parser to compete with closed cloud services (LlamaParse, Textract,
Azure DocIntel). It joined the **LF AI & Data Foundation** in 2025 and
shipped **v2.0** with a unified `DocumentConverter` API and Granite-Docling,
a 258 M-parameter vision-language model trained for document layout.

### Headline capabilities

- **Multi-format input**: PDF, DOCX, PPTX, XLSX, HTML, Markdown, AsciiDoc,
  PNG / JPG / TIFF (via OCR), MP3 (via Whisper), USPTO XML, JATS XML.
- **Layout-aware**: detects headings, paragraphs, lists, captions,
  footnotes, sidebars, page numbers.
- **Table extraction**: per-cell structure with header / spanning support.
- **Formula recognition**: equations exported as LaTeX.
- **Code-block recognition**: programming language detection.
- **Reading order** that respects multi-column and floats.
- **OCR pipeline**: optional EasyOCR / Tesseract / RapidOCR / kserve-triton.
- **Output**: `DoclingDocument` (rich tree) → Markdown, JSON, HTML, DocTags.

In 2026 benchmarks Docling scores **0.882 overall** on
opendataloader-bench, beating Unstructured hi_res (0.841) and
PyMuPDF4LLM (0.732), and second only to OpenDataLoader's hybrid mode.

---

## 2. Installation & Dependency Weight

```bash
pip install "docling==2.93.0"
```

This installs:

| Layer | Packages | Approx size |
|-------|----------|-------------|
| Core            | docling, docling-core, docling-parse, docling-ibm-models | 50 MB |
| Vision / OCR    | torch, torchvision, transformers, accelerate, safetensors | **~2.5 GB** |
| Table / layout  | numpy, scipy, pillow, opencv-python-headless | 200 MB |
| Misc            | huggingface-hub, beautifulsoup4, lxml, pandas, pydantic | 80 MB |

After first run Docling downloads its default model bundle from Hugging Face:

| Model                           | Size  |
|---------------------------------|-------|
| Granite-Docling-258M            | 520 MB |
| Layout (RT-DETR)                | 35 MB |
| TableFormer                     | 105 MB |
| EasyOCR (when enabled)          | 65 MB |

**Total disk footprint after warmup: about 3.5 GB**, comparable to a small
container image. This is *exactly* the kind of dependency Lake4Rag's
"BYOP" philosophy refuses to put in the core install.

### Slim variant

Since v2.92.0 there is **`docling-slim`**, which omits the vision model
and is appropriate when you only need DOCX/HTML/Markdown conversion:

```bash
pip install "docling[slim]"   # ~150 MB, no PyTorch
```

This is the most realistic path for a Lake4Rag user who wants Docling for
DOCX/PPTX/HTML and uses PyMuPDF / pypdfium2 for PDFs.

---

## 3. Supported Input Formats

| Format | Library used | Quality |
|--------|--------------|---------|
| PDF    | docling-parse + Granite-Docling | excellent |
| DOCX   | python-docx + custom XML walkers | excellent |
| PPTX   | python-pptx + layout heuristics  | excellent |
| XLSX   | openpyxl                         | good     |
| HTML   | beautifulsoup4 + readability     | good     |
| Markdown / AsciiDoc | mistune + custom        | good     |
| PNG / JPG / TIFF (scanned) | EasyOCR / Tesseract | good |
| Audio (.wav / .mp3) | whisper (optional)      | OK       |
| USPTO patent XML, JATS, MET XML | bespoke parsers | excellent (niche) |

This is the broadest format coverage of any open-source library on the
market — broader than Unstructured, and broader than MarkItDown.

---

## 4. Output Formats

Docling has a unified intermediate representation called
**`DoclingDocument`** (a Pydantic model) that can be exported to:

- **Markdown** — RAG-friendly, tables as GFM tables, equations as `$...$`.
- **JSON** — full DOM with bounding boxes and provenance.
- **HTML** — round-trippable, with CSS classes per element type.
- **DocTags** — IBM's compact tag-based format for VLM training.
- **DocLang** (since v2.92.0) — LLM-readable structured language.

Markdown is the canonical RAG output:

```python
from docling.document_converter import DocumentConverter

doc = DocumentConverter().convert("paper.pdf").document
print(doc.export_to_markdown()[:500])
```

---

## 5. Speed (2026)

Numbers from the official Docling production guide (NVIDIA L4 GPU,
batch size 1):

| Pipeline               | Hardware | Pages / sec |
|------------------------|----------|------------:|
| Standard (RT-DETR + TableFormer) | L4 GPU | ~8.8 (114 ms / page) |
| Standard               | M3 Pro CPU | ~1.3 (760 ms / page) |
| VLM (Granite-Docling)  | L4 GPU | ~2.5 |
| VLM                    | CPU | ~0.2 |
| docling-slim (no PDF)  | CPU | ~30 |

So:

- On GPU it is fast enough for production RAG ingestion.
- On CPU it is much slower than PyMuPDF, but the layout fidelity is
  worth it for hard documents.

---

## 6. Code Example: Lake4Rag DoclingParser

```python
from __future__ import annotations

from pathlib import Path
import polars as pl
from lake4rag.parsers.base import BaseParser


class DoclingParser(BaseParser):
    """Layout-aware multi-format parser backed by IBM Docling.

    Returns one row per *document* (the framework prefers this granularity;
    the chunker layer will produce per-page or per-section chunks later).
    """

    name = "docling"
    SUPPORTED_EXT = {
        ".pdf", ".docx", ".pptx", ".xlsx",
        ".html", ".htm", ".md", ".adoc",
        ".png", ".jpg", ".jpeg", ".tiff",
    }

    def __init__(self, *, ocr: bool = True, table_mode: str = "accurate") -> None:
        try:
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import (
                DocumentConverter,
                PdfFormatOption,
            )
            from docling.datamodel.base_models import InputFormat
        except ImportError as e:
            raise ImportError(
                "DoclingParser requires the optional `docling` package. "
                "Install with: pip install 'lake4rag[docling]'"
            ) from e

        opts = PdfPipelineOptions()
        opts.do_ocr = ocr
        opts.table_structure_options.mode = table_mode

        self._converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED_EXT

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        result = self._converter.convert(str(path))
        markdown = result.document.export_to_markdown()
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": _content_type_for(path.suffix),
            "page_count": _safe_attr(result.document, "num_pages", default=None),
            "table_count": sum(1 for _ in result.document.tables),
            "figure_count": sum(1 for _ in result.document.pictures),
            "size_bytes": path.stat().st_size,
            "engine": "docling",
            "engine_version": _docling_version(),
        }

        df = pl.DataFrame(
            {
                "doc_id": [str(path)],
                "raw_text": [markdown],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)


def _content_type_for(suffix: str) -> str:
    return {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".html": "text/html", ".htm": "text/html",
        ".md":   "text/markdown", ".adoc": "text/x-asciidoc",
        ".png":  "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
    }.get(suffix.lower(), "application/octet-stream")


def _safe_attr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _docling_version() -> str:
    try:
        from importlib.metadata import version
        return version("docling")
    except Exception:
        return "unknown"
```

### Per-page chunking variant

If you need page-granular output (recommended for chunkers downstream):

```python
result = self._converter.convert(file_path)

rows = []
for page_no, page in enumerate(result.document.pages.values(), start=1):
    text = page.export_to_markdown()
    rows.append((f"{file_path}::page-{page_no}", text, {"page": page_no, ...}))

return pl.DataFrame(
    {
        "doc_id":   [r[0] for r in rows],
        "raw_text": [r[1] for r in rows],
        "metadata": [self._encode_meta(r[2]) for r in rows],
    },
    schema=self.OUTPUT_SCHEMA,
)
```

---

## 7. Quality on Hard Cases

| Case | Score (1-5) | Notes |
|------|------------:|-------|
| Multi-column journal article | 5 | Reading order is excellent |
| Borderless financial table   | 4 | Better than Unstructured; not as good as Camelot for very small text |
| Math-heavy paper             | 5 | LaTeX export of equations is uniquely good |
| Scanned invoice (low DPI)    | 3 | Use Textract / Azure for invoices |
| Slide deck (PPTX)            | 4 | Captures titles, body, speaker notes |
| HTML article                 | 4 | Strips boilerplate, keeps headings |

---

## 8. Configuration Cheatsheet

```python
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat

opts = PdfPipelineOptions(
    do_ocr=True,
    do_table_structure=True,
    table_structure_options=TableStructureOptions(mode="accurate"),
    generate_page_images=False,
    images_scale=1.0,
)

converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)
```

Useful environment variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `HF_HOME` | `~/.cache/huggingface` | Where models live (point to mounted volume in containers) |
| `DOCLING_DEVICE` | auto | `cpu`, `cuda`, `mps` |
| `OMP_NUM_THREADS` | `4` | Tune for CPU pipelines |

---

## 9. When to Choose Docling

**Choose Docling when**:

- Quality matters more than throughput.
- You ingest a mix of formats (PDF + DOCX + PPTX + HTML).
- You need formula / table extraction in Markdown form.
- You want a **fully open** alternative to LlamaParse / Textract.
- You can run a GPU container or are OK with CPU latency for batch jobs.

**Avoid Docling when**:

- You need to ship a < 100 MB Lambda zip.
- You ingest millions of pages per hour and PyMuPDF is "good enough".
- Your environment forbids automatic model downloads (set up offline
  cache with `huggingface-cli download`).

---

## 10. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
docling = ["docling>=2.90,<3.0"]
docling-slim = ["docling[slim]>=2.92,<3.0"]
```

Provide `DoclingParser` in the `lake4rag.parsers.contrib.docling` module so
that the import is lazy and never executed in the default install path.

```python
# lake4rag/parsers/__init__.py
def __getattr__(name):
    if name == "DoclingParser":
        from lake4rag.parsers.contrib.docling import DoclingParser
        return DoclingParser
    raise AttributeError(name)
```

---

## 11. Sources

1. Docling repo — <https://github.com/docling-project/docling>
2. Docling models repo — <https://github.com/docling-project/docling-ibm-models>
3. PyPI — <https://pypi.org/project/docling/>
4. CHANGELOG — <https://github.com/docling-project/docling/blob/main/CHANGELOG.md>
5. v2.93.0 release notes — <https://github.com/docling-project/docling/releases/tag/v2.93.0>
6. IBM announcement (Granite-Docling) — <https://www.ibm.com/granite/docs/models/docling>
7. Production deployment guide (Iterathon) — <https://iterathon.tech/blog/docling-production-deployment-guide-2026>
8. opendataloader-bench results — <https://www.opendataloader.org/docs/benchmark>
9. LF AI & Data project page — <https://lfaidata.foundation/projects/docling/>
