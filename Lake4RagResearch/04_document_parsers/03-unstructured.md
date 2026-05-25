# Unstructured.io — Universal "Partition" Library

> **TL;DR.** `unstructured` is the de-facto Swiss-army knife of document
> parsing in the LangChain era: 25+ formats, the famous `partition()` API,
> and Apache 2.0 licensing. The catch is **install bloat** — the full
> "hi-res" pipeline drags in 3+ GB of inference / OCR / vision deps. For
> Lake4Rag it is a great **opt-in** parser, especially for users who want
> the *element-level* granularity (Title, NarrativeText, Table, etc.).

- **Project**: <https://github.com/Unstructured-IO/unstructured>
- **PyPI (open-source library)**: <https://pypi.org/project/unstructured/>
- **PyPI (cloud client)**: <https://pypi.org/project/unstructured-client/>
- **Latest open-source version**: **0.22.28** (April 2026)
- **Latest cloud client**: **0.42.12** (March 2026)
- **License (library)**: **Apache-2.0** (compatible with Lake4Rag)
- **License (client)**: MIT
- **Python**: 3.10 – 3.13

---

## 1. Two Different Products

This is a common source of confusion:

| Package | Purpose | License | When to use |
|---------|---------|---------|-------------|
| `unstructured` | Open-source Python library; runs locally | **Apache-2.0** | You want a free, on-prem, multi-format parser |
| `unstructured-client` | Thin SDK for the Unstructured Serverless / Self-Hosted API | MIT | You pay Unstructured for managed inference |

Lake4Rag's BYOP guidance applies to both, but only the open-source
`unstructured` package is relevant to a free-and-fair default.

---

## 2. The "Partition" Concept

Unstructured's central abstraction is the **`Element`** — every document
becomes a flat list of typed elements:

```python
from unstructured.partition.auto import partition

elements = partition(filename="contract.pdf")
for el in elements[:5]:
    print(type(el).__name__, repr(el.text[:80]))
```

Output:

```
Title          'CONTRACT FOR SERVICES'
NarrativeText  'This Agreement is made and entered into as of January 1 ...'
Header         'Page 1 of 3'
Table          '| Item | Qty | Price |\n|------|-----|-------|...'
ListItem       '1. Definitions'
```

Element classes include `Title`, `NarrativeText`, `Header`, `Footer`,
`ListItem`, `Table`, `Image`, `FigureCaption`, `Address`, `EmailAddress`,
`PageBreak`, `Formula`, `CodeSnippet`. Each element has `.metadata`
(page number, file name, language, parent ID, coordinates).

Element-level granularity is unique to Unstructured; for Lake4Rag this
means you can either flatten everything to one big string per document
(simple) or surface each element as its own row (richer chunking).

---

## 3. Installation Variants

```bash
# Tiny — only stdlib + small parsers (text, html, csv, eml, msg, json)
pip install unstructured

# Add specific format groups
pip install "unstructured[pdf]"      # ~700 MB (pdfminer + pi_heif + ...)
pip install "unstructured[docx]"     # ~30 MB
pip install "unstructured[pptx]"     # ~30 MB
pip install "unstructured[xlsx]"     # ~10 MB
pip install "unstructured[md]"       # ~5 MB
pip install "unstructured[image]"    # ~700 MB (PIL + tesseract bridge)

# Mega bundle: every format + ML inference + OCR (~3.5 GB)
pip install "unstructured[all-docs]"
```

### Install size by feature

| Extra        | Disk after install | Pulls in |
|--------------|-------------------:|----------|
| (none)       | ~12 MB | python-magic, lxml, chardet |
| `[pdf]`      | ~700 MB | pdfminer.six, pdfplumber, pypdf, pi_heif |
| `[image]`    | ~700 MB | Pillow, pytesseract, opencv-python |
| `[local-inference]` | **~3 GB** | torch, transformers, layoutparser, detectron2, onnxruntime |
| `[all-docs]` | **~3.5 GB** | everything above + python-docx, python-pptx, openpyxl |

This is what people mean when they say "unstructured is heavy". The base
install is fine; the *useful* installs are not.

### "hi_res" PDF strategy needs a system OCR engine

For `partition_pdf(strategy="hi_res")` you also need:

- **Tesseract OCR** (`apt install tesseract-ocr` or `brew install tesseract`)
- **Poppler** (`apt install poppler-utils` or `brew install poppler`)
- **libmagic** (`apt install libmagic1`)

In a Docker image that easily adds another ~250 MB.

---

## 4. Strategies for PDFs

`partition_pdf(strategy=...)` chooses the inference path:

| Strategy | What it does | Speed | Quality |
|----------|--------------|------:|--------:|
| `"fast"` | Pure pdfminer text extraction; no ML | fastest | low (no layout) |
| `"hi_res"` | Layout model + OCR fallback | slow | high |
| `"ocr_only"` | Always rasterize + Tesseract | slow | medium (loses native text) |
| `"auto"` | Heuristic to pick `fast` or `hi_res` | varies | varies |

In 2026 benchmarks:

- **Standard (`auto`)**: 0.686 overall, 0.000 on tables (!)
- **`hi_res`**: 0.841 overall, 0.588 on tables, **3.0 s / page**

Verdict: only `hi_res` is competitive with Docling, and it is *significantly
slower*. For Lake4Rag users this means: pick Unstructured if you love its
element model; pick Docling if you only care about output quality.

---

## 5. Supported Input Formats

Unstructured advertises **25+ formats**:

| Category | Formats |
|----------|---------|
| Text / markup | `.txt`, `.md`, `.rst`, `.org` |
| Office | `.docx`, `.doc`, `.pptx`, `.ppt`, `.xlsx`, `.xls`, `.csv`, `.tsv`, `.odt` |
| PDF | `.pdf` |
| Web | `.html`, `.xml`, `.rss` |
| Email | `.eml`, `.msg` |
| Images (with OCR) | `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, `.heic` |
| eBooks | `.epub` |
| Code / config | `.json`, `.yaml`, `.toml`, `.py` (limited) |

Coverage rivals Docling on Office formats and beats it on email
(`.eml`/`.msg`).

---

## 6. Output Format

`partition()` returns a `list[Element]`. Common conversions:

```python
from unstructured.partition.auto import partition
from unstructured.staging.base import elements_to_json, convert_to_dict

els = partition("memo.docx")

text = "\n\n".join(el.text for el in els if el.text)

json_blob = elements_to_json(els)

rows = convert_to_dict(els)
```

`elements_to_json` produces stable JSON that downstream chunkers can
consume directly. The "category" field of each element is what makes
Unstructured-shaped chunks information-dense.

---

## 7. Code Example: Lake4Rag UnstructuredParser

```python
from __future__ import annotations

from pathlib import Path
import polars as pl
from lake4rag.parsers.base import BaseParser


class UnstructuredParser(BaseParser):
    """Wrap unstructured-io with Lake4Rag's parser contract.

    Args:
        strategy: "auto", "fast", "hi_res", or "ocr_only" (PDFs only).
        flatten:  If True, return a single row per file (concatenated
                  text). If False, return one row per element.
    """

    name = "unstructured"

    def __init__(self, *, strategy: str = "auto", flatten: bool = True) -> None:
        try:
            from unstructured.partition.auto import partition  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "UnstructuredParser requires the 'unstructured' library. "
                "Install with: pip install 'lake4rag[unstructured]'"
            ) from e

        self.strategy = strategy
        self.flatten = flatten

    def parse(self, file_path: str) -> pl.DataFrame:
        from unstructured.partition.auto import partition

        path = Path(file_path)
        kwargs = {}
        if path.suffix.lower() == ".pdf":
            kwargs["strategy"] = self.strategy

        elements = partition(filename=str(path), **kwargs)

        if self.flatten:
            text = "\n\n".join(e.text for e in elements if e.text)
            meta = self._meta(path, elements)
            df = pl.DataFrame(
                {
                    "doc_id": [str(path)],
                    "raw_text": [text],
                    "metadata": [self._encode_meta(meta)],
                },
                schema=self.OUTPUT_SCHEMA,
            )
            return self._validate(df)

        doc_ids: list[str] = []
        texts:   list[str] = []
        metas:   list[str] = []
        for i, el in enumerate(elements):
            doc_ids.append(f"{path}::{i:05d}")
            texts.append(el.text or "")
            metas.append(
                self._encode_meta(
                    {
                        "parser": self.name,
                        "source_path": str(path),
                        "content_type": getattr(el.metadata, "filetype", None) or path.suffix,
                        "category": type(el).__name__,
                        "page_number": getattr(el.metadata, "page_number", None),
                        "language": getattr(el.metadata, "languages", None),
                        "element_index": i,
                    }
                )
            )
        df = pl.DataFrame(
            {"doc_id": doc_ids, "raw_text": texts, "metadata": metas},
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)

    @staticmethod
    def _meta(path: Path, elements) -> dict:
        return {
            "parser": "unstructured",
            "source_path": str(path),
            "content_type": "application/pdf" if path.suffix.lower() == ".pdf" else "application/octet-stream",
            "element_count": len(elements),
            "categories": sorted({type(e).__name__ for e in elements}),
            "size_bytes": path.stat().st_size,
        }
```

---

## 8. Speed (2026)

| Pipeline                     | Pages / sec | Notes |
|------------------------------|------------:|-------|
| `partition_pdf(strategy="fast")` | ~25 | Pure pdfminer; no layout |
| `partition_pdf(strategy="auto")` | ~5 | Falls back to hi_res for scanned pages |
| `partition_pdf(strategy="hi_res")` | ~0.3 | Layout model + Tesseract |
| `partition("doc.docx")`       | ~50 | Pure python-docx |
| `partition("page.html")`      | ~100 | BeautifulSoup-based |

Tested on a 50-page mixed corpus, M3 Pro CPU. Numbers from
opendataloader-bench (PDF) and our internal smoke test (others).

---

## 9. When to Use Unstructured

**Use it when**:

- You need element-level granularity (`Title` / `Table` / `NarrativeText`).
- You ingest a heterogeneous mix including emails, HTML pages, Office
  docs, and PDFs.
- You want one library to rule them all and can pay the install cost.
- You have GPUs available and want to use `hi_res` for accuracy.

**Skip it when**:

- You need slim Docker images.
- You ingest *only* PDFs and quality matters → use Docling.
- You ingest *only* PDFs and speed matters → use PyMuPDF or pypdfium2.
- You need a managed cloud service → use LlamaParse / Textract / Azure.

---

## 10. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
unstructured = ["unstructured[md,docx,pptx]>=0.22,<1.0"]
unstructured-pdf = ["unstructured[pdf,image,local-inference]>=0.22,<1.0"]
```

Two distinct extras matter because most users do not need the **3 GB**
`unstructured-pdf` install. Document the system-package requirements
(tesseract, poppler) in the README to avoid silent failures.

---

## 11. Sources

1. GitHub — <https://github.com/Unstructured-IO/unstructured>
2. PyPI (lib) — <https://pypi.org/project/unstructured/>
3. Docs — <https://docs.unstructured.io/open-source/introduction/overview>
4. License (Apache 2.0) — <https://github.com/Unstructured-IO/unstructured/blob/main/LICENSE.md>
5. partition.py — <https://github.com/Unstructured-IO/unstructured/blob/main/unstructured/partition/auto.py>
6. PDF strategy issue (#2128) — <https://github.com/Unstructured-IO/unstructured/issues/2128>
7. Cloud client — <https://github.com/Unstructured-IO/unstructured-python-client>
8. opendataloader-bench — <https://www.opendataloader.org/docs/benchmark>
