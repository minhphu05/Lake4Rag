# PyMuPDF (fitz) — Fast PDF Extraction (with an AGPL Catch)

> **TL;DR.** PyMuPDF is the fastest, most feature-complete pure-Python PDF
> library on the market — but it is **dual-licensed under AGPL-3.0 / Artifex
> Commercial**. Shipping it as a hard dependency in an Apache-2.0 framework
> would force every Lake4Rag user (including SaaS / commercial users) to
> either open-source their entire app under AGPL or buy a commercial license
> from Artifex. Therefore PyMuPDF must be an **opt-in extra**
> (`lake4rag[pdf]`), never a core dependency.

- **Project**: <https://github.com/pymupdf/PyMuPDF>
- **PyPI**: <https://pypi.org/project/PyMuPDF/>
- **Docs**: <https://pymupdf.readthedocs.io/en/latest/>
- **Latest version**: **1.27.2.3** (released 2026-04-24)
- **Python support**: 3.10 – 3.14 (manylinux/macOS/Windows wheels)
- **License**: **AGPL-3.0** OR Artifex Commercial (dual)

---

## 1. Why PyMuPDF Matters

PyMuPDF is a Python binding to the C library **MuPDF** (developed by
Artifex Software). MuPDF underpins many enterprise PDF stacks — including
the ePub/PDF reader on millions of Android devices — and is renowned for
its raw extraction speed.

In a 2026 head-to-head benchmark on PDF Oxide, PyMuPDF achieved a
**mean text extraction time of 4.6 ms / page (p99 = 28 ms)** —
roughly an order of magnitude faster than `pdfplumber`, and ~3× faster than
`pypdf`.

It also offers far more than text:

| Feature                       | Supported? |
|-------------------------------|------------|
| Plain text extraction          | yes |
| Layout / blocks / words / dict | yes |
| Tables (since 1.23)           | yes |
| Image extraction              | yes |
| Embedded fonts / metadata     | yes |
| Page rendering to PNG / SVG   | yes |
| PDF redaction / annotation    | yes |
| OCR (via Tesseract bridge)    | yes (optional) |
| EPUB, XPS, FB2 parsing        | yes |

This breadth is why PyMuPDF (sometimes spelled `fitz`, the original module
name) is the reference implementation for the *fast path* in nearly every
modern RAG framework.

---

## 2. The License Problem in Detail

PyMuPDF inherits MuPDF's licensing scheme:

> **Licensed under the GNU AGPL 3.0, with a separate Artifex Commercial
> License available for users who cannot comply with AGPL.**

### What AGPL-3.0 actually requires

Section 13 of the AGPL is the relevant clause:

> "If you modify the Program, your modified version must prominently
> offer all users interacting with it remotely through a computer network
> ... an opportunity to receive the Corresponding Source of your version
> by providing access to the Corresponding Source from a network server
> at no charge."

Because Lake4Rag is intended to power **RAG ingestion pipelines**, virtually
every realistic deployment is "interaction over a network" — a SaaS chatbot,
a FastAPI service, a Streamlit app behind nginx. AGPL would therefore
require those users to publish the full source of their application stack.

For an enterprise customer, that is usually a non-starter. Artifex's
commercial license solves it but pricing is private and starts in the
**low five figures USD** for production deployments.

### Why this matters for Lake4Rag

| Scenario | If PyMuPDF is `pip install`'d as a Lake4Rag dep | If users opt in via `lake4rag[pdf]` |
|----------|------------------------------------------------|-------------------------------------|
| Hobbyist | Forced to publish their RAG bot under AGPL | Free choice; they accept AGPL by installing |
| Startup SaaS | Either open-source everything or pay Artifex $$$$ | Same, but it is an *informed* opt-in |
| Bank / Insurer | Legal team blocks the upgrade | Legal team blocks the *extra*, core still usable |
| Lake4Rag itself | Apache 2.0 + AGPL = **fundamentally incompatible** | Lake4Rag stays cleanly Apache 2.0 |

**Therefore: PyMuPDF must be an optional extra, with prominent license
warnings in the docs.** Lake4Rag's own code never imports `fitz` at module
load time; it is imported inside `FastPDFParser.__init__` so that uninstalling
the extra does not break the package.

For Apache-2.0-friendly alternatives see `pypdfium2` (BSD/Apache),
`pdfminer.six` (MIT), `pdfplumber` (MIT), or Microsoft's `markitdown` (MIT).

---

## 3. Installation & Dependency Footprint

```bash
pip install PyMuPDF==1.27.2.3
```

| Dimension                | Value |
|--------------------------|-------|
| Wheel size (manylinux x86_64) | ~22 MB |
| Installed disk usage       | ~30 MB |
| Required Python deps       | **None** (statically linked C lib) |
| Cold import time           | ~50 ms |
| First open of a 100-page PDF | ~30 ms |

That zero-Python-deps property is rare and very attractive — installing
PyMuPDF will not pull in NumPy, Pillow, PyTorch, or anything else. It is
almost as light as the standard library.

For markdown-flavoured RAG output (preserves headings, tables, lists),
the companion package **`pymupdf4llm`** (also AGPL/Artifex) wraps PyMuPDF:

```bash
pip install pymupdf4llm
# md_text = pymupdf4llm.to_markdown("invoice.pdf")
```

---

## 4. Supported Input Formats

| Format | Supported | Notes |
|--------|-----------|-------|
| `.pdf` | yes | First-class; full feature set |
| `.epub` | yes | Treated as page collections |
| `.xps` / `.oxps` | yes | Microsoft format; OK quality |
| `.fb2`, `.cbz`, `.svg` | yes | Best-effort |
| `.mobi` | no | Use Calibre or `markitdown` |
| `.docx`, `.pptx` | no | Out of scope; use `python-docx` or MarkItDown |
| `.html`, `.md` | no | Use `markitdown`, `tika`, or stdlib |

For RAG, the killer combo is `.pdf` + `.epub`. Everything else should be
delegated to a different parser via Lake4Rag's `AutoParser`.

---

## 5. Layout Quality

PyMuPDF's `page.get_text(...)` accepts several modes that trade speed for
structure:

| Mode    | What you get | Speed | Use it for |
|---------|--------------|-------|------------|
| `"text"` | Plain text in reading order | fastest | RAG text extraction |
| `"blocks"` | List of `(x0,y0,x1,y1, text, block_no, ...)` | fast | Multi-column splitting |
| `"words"` | Per-word bounding boxes | medium | Highlighting, OCR alignment |
| `"dict"` | Full hierarchy: pages → blocks → lines → spans → chars | slow | Custom layout pipelines |
| `"html"` | Loosely-styled HTML | slow | Quick visual checks |
| `"xml"` | Structured XML (TET-like) | slow | Pre-processing for ML |
| `"json"` | Same as `dict` but JSON-encoded | slow | Streaming to S3 |

**Multi-column documents**: `get_text("text")` follows MuPDF's reading-order
heuristic and usually does the right thing for two-column journals; it
falls down on heavily-designed magazines and academic conference papers
with floats / sidebars. For those, switch to `"blocks"` and re-order
manually, or use Docling.

**Tables (`Page.find_tables()` since v1.23)**:

```python
import pymupdf

doc = pymupdf.open("report.pdf")
for page in doc:
    tabs = page.find_tables()
    for t in tabs:
        df = t.to_pandas()
```

Quality is *good* on grid-lined tables and *mediocre* on borderless
"financial table" layouts; Camelot or pdfplumber win there.

**Formulas / equations**: Not detected as math. They come out as best-effort
plain text (often gibberish for Unicode math symbols). Use Docling or
Marker if formula extraction matters.

---

## 6. Speed Benchmarks (2026)

Numbers below are from the public 2026 benchmarks on PDF Oxide and
opendataloader-bench:

| Library      | Mean ms / page | p99 ms / page | Pages / sec |
|--------------|---------------:|--------------:|------------:|
| PyMuPDF       | 4.6            | 28            | ~217        |
| pypdf 5.x     | 14             | 65            | ~71         |
| pdfminer.six  | 38             | 220           | ~26         |
| pdfplumber    | 41             | 240           | ~24         |
| pypdfium2     | 6.0            | 32            | ~166        |
| Docling (CPU) | 760            | 2 400         | ~1.3        |

Sources:
- <https://pdf.oxide.fyi/docs/comparison/pymupdf-vs-pypdf>
- <https://www.opendataloader.org/docs/benchmark>

PyMuPDF is consistently the fastest pure-Python PDF library by a wide
margin. The only thing competitive on raw text is `pypdfium2`.

---

## 7. Quality Benchmarks (2026)

From `opendataloader-bench` (overall accuracy on a 200-doc mixed corpus):

| Library          | Reading order | Table fidelity | Heading hierarchy | Overall |
|------------------|--------------:|---------------:|------------------:|--------:|
| Docling 2.93     | 0.898 | 0.887 | 0.824 | **0.882** |
| Unstructured hi_res | 0.812 | 0.588 | 0.741 | 0.841 |
| OpenDataLoader hybrid | 0.910 | 0.870 | 0.800 | **0.907** |
| **PyMuPDF4LLM**  | **0.885** | 0.401 | 0.640 | 0.732 |
| pypdf            | 0.620 | 0.140 | 0.380 | 0.501 |

Read this as: *PyMuPDF nails reading order but cannot reconstruct complex
tables; for a layout-aware Markdown export use Docling on top.*

---

## 8. Code Example: a Lake4Rag-shaped `FastPDFParser`

This is essentially the implementation Lake4Rag ships in
`lake4rag.parsers.pdf` (kept opt-in via `lake4rag[pdf]`):

```python
from __future__ import annotations

import os
from pathlib import Path
import polars as pl

from lake4rag.parsers.base import BaseParser


class FastPDFParser(BaseParser):
    """Extract plain text from PDFs using PyMuPDF (AGPL, opt-in)."""

    name = "fast_pdf"
    EXTENSIONS = (".pdf",)

    def __init__(
        self,
        *,
        join_pages_with: str = "\n\n",
        skip_blank_pages: bool = True,
        text_mode: str = "text",
    ) -> None:
        try:
            import pymupdf
        except ImportError as e:
            raise ImportError(
                "FastPDFParser requires PyMuPDF (AGPL). "
                "Install with: pip install 'lake4rag[pdf]'"
            ) from e
        self.join_pages_with = join_pages_with
        self.skip_blank_pages = skip_blank_pages
        self.text_mode = text_mode

    def supports(self, file_path: str) -> bool:
        return os.path.splitext(file_path)[1].lower() in self.EXTENSIONS

    def parse(self, file_path: str) -> pl.DataFrame:
        import pymupdf

        path = Path(file_path)
        pages: list[str] = []
        with pymupdf.open(file_path) as doc:
            page_count = doc.page_count
            for page in doc:
                txt = page.get_text(self.text_mode) or ""
                if self.skip_blank_pages and not txt.strip():
                    continue
                pages.append(txt)

        text = self.join_pages_with.join(pages)
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "application/pdf",
            "page_count": page_count,
            "kept_pages": len(pages),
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

### One-page table extraction variant

```python
import pymupdf

with pymupdf.open("invoice.pdf") as doc:
    page = doc[0]
    for tab in page.find_tables():
        df = tab.to_pandas()
        print(df.head())
```

### Markdown export (via `pymupdf4llm`, also AGPL)

```python
import pymupdf4llm

md = pymupdf4llm.to_markdown(
    "paper.pdf",
    page_chunks=True,
    write_images=False,
    extract_words=False,
    show_progress=False,
)
for chunk in md[:2]:
    print(chunk["metadata"]["page"], chunk["text"][:200])
```

---

## 9. When to Use PyMuPDF in Lake4Rag

**Use it when**:

- You need **maximum throughput** on born-digital PDFs (millions of pages).
- You can accept the AGPL terms or have an Artifex commercial license.
- Your documents are mostly single-column text or simple two-column.
- You want zero Python dependencies — easy to ship in slim Docker images.
- You also need page rendering / image extraction in the same pipeline.

**Skip it when**:

- Your application is closed-source SaaS and you cannot pay Artifex.
  (Choose `pypdfium2` + `pdfplumber`, or `markitdown` instead.)
- You need **layout-aware Markdown** with table reconstruction
  (use Docling or LlamaParse).
- You need **OCR for scans**. PyMuPDF's OCR is a thin Tesseract bridge;
  Docling / Textract / Azure DocIntel are far better.
- Your PDFs are heavy on math, code blocks, multi-column with floats —
  use Docling or Marker.

---

## 10. Lake4Rag Packaging Recommendation

In `pyproject.toml`:

```toml
[project.optional-dependencies]
pdf = ["pymupdf>=1.26,<2.0"]
pdf-apache = ["pypdfium2>=5.0,<6.0", "pdfminer.six>=20240706"]
```

Document this prominently in the `README` and on the
`FastPDFParser` docstring:

> **License notice.** `lake4rag[pdf]` installs PyMuPDF (AGPL-3.0). If you
> need an Apache-compatible alternative, install `lake4rag[pdf-apache]`
> instead which uses pypdfium2 + pdfminer.six.

The `AutoParser` should detect which extra is installed and pick the
matching parser at runtime — never silently install AGPL code.

---

## 11. Sources

1. PyMuPDF on PyPI — <https://pypi.org/project/PyMuPDF/>
2. PyMuPDF GitHub — <https://github.com/pymupdf/PyMuPDF>
3. PyMuPDF docs — <https://pymupdf.readthedocs.io/en/latest/>
4. PyMuPDF v1.27.2.3 release — <https://github.com/pymupdf/PyMuPDF/releases/tag/1.27.2.3>
5. PDF Oxide 2026 benchmark — <https://pdf.oxide.fyi/docs/comparison/pymupdf-vs-pypdf>
6. opendataloader-bench — <https://github.com/opendataloader-project/opendataloader-bench>
7. Artifex commercial licensing — <https://artifex.com/licensing/>
8. AGPL-3.0 full text — <https://www.gnu.org/licenses/agpl-3.0.html>
9. PyMuPDF4LLM — <https://github.com/pymupdf/pymupdf4llm>
10. pypdfium2 (Apache alternative) — <https://github.com/pypdfium2-team/pypdfium2>
