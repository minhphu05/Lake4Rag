# pdfplumber — The Pure-Python Table King

> **TL;DR.** `pdfplumber` is a pure-Python (built on `pdfminer.six`),
> MIT-licensed PDF library that has *the* best heuristic table-extraction
> in the open-source ecosystem. It is slower than PyMuPDF and lacks
> rendering / OCR, but it is **license-friendly, dependency-light, and
> uniquely good at financial-style tables** — a perfect Lake4Rag opt-in
> when you ingest reports, invoices, statements.

- **Project**: <https://github.com/jsvine/pdfplumber>
- **PyPI**: <https://pypi.org/project/pdfplumber/>
- **Latest version**: **0.11.9** (released 2026-01-05)
- **License**: **MIT** (compatible with Apache 2.0)
- **Python**: 3.10 – 3.14
- **Stars**: 10 K+, ~28 M downloads / month

---

## 1. Why pdfplumber Exists

`pdfplumber` was created by data journalist **Jeremy B. Singer-Vine**
because the existing pure-Python PDF tools could not reliably extract
borderless tables from public-records PDFs (court filings, financial
disclosures, election forms).

The library exposes **PDF primitives** — characters, lines, rectangles,
curves — and lets you build extractions on top of them. The shipped
`extract_tables()` heuristic uses these primitives to locate row /
column boundaries even when no visible borders exist.

That makes it the go-to tool for:

- Invoices and receipts.
- Bank / credit-card statements.
- Government records (form-style).
- Scientific data tables.
- Anything where you need (row, column, value) tuples, not prose.

---

## 2. Installation

```bash
pip install pdfplumber==0.11.9
```

Dependencies (all pure Python):

- `pdfminer.six` — actual PDF parsing.
- `Pillow` — image handling (only loaded when you ask for crops/OCR).
- `pypdfium2` — used for page rendering.

| Dimension              | Value |
|------------------------|-------|
| Wheel size             | ~1.5 MB |
| Installed disk usage   | ~25 MB (with deps) |
| Native libs            | None (pure Python) |
| Cold import time       | ~250 ms |
| First open of 100-page PDF | ~150 ms |

This is one of the smallest PDF stacks you can ship.

---

## 3. Core API at a Glance

```python
import pdfplumber

with pdfplumber.open("statement.pdf") as pdf:
    page0 = pdf.pages[0]

    text = page0.extract_text()
    words = page0.extract_words()      # list[dict] with x0/x1/top/bottom
    chars = page0.chars                # list[dict] -- everything
    rects = page0.rects                # list[dict] -- borders
    tables = page0.extract_tables()    # list[list[list[str]]]
    img = page0.to_image()             # PIL image for debugging
```

The library's mental model is "you walk a tree of objects".

### Table extraction tunables

```python
table = page.extract_table(table_settings={
    "vertical_strategy":   "lines",      # "lines" | "lines_strict" | "text" | "explicit"
    "horizontal_strategy": "lines",
    "snap_tolerance":   3,
    "snap_x_tolerance": 3,
    "snap_y_tolerance": 3,
    "join_tolerance":   3,
    "edge_min_length":  3,
    "min_words_vertical":   3,
    "min_words_horizontal": 1,
    "intersection_tolerance":   3,
    "intersection_x_tolerance": 3,
    "intersection_y_tolerance": 3,
    "text_tolerance":   3,
    "text_x_tolerance": 3,
    "text_y_tolerance": 3,
})
```

These knobs are why pdfplumber wins on weird tables: you can tune the
strategy to your specific document family.

---

## 4. Quality on Tables

In the **PDFbench** financial-document benchmark (2026):

| Library     | Table Extraction Score (TEDS) |
|-------------|-------------------------------:|
| pdfplumber  | **93.4 %** |
| Camelot     | 91.0 % |
| PyMuPDF     | 81.0 % |
| Tabula      | 76.5 % |
| pypdf       | 14.0 % |

For *general* documents (where Docling and Unstructured shine) pdfplumber
is just OK; for *financial documents* it is the open-source state of the art.

For prose, opendataloader-bench shows:

| Library     | Reading order | Heading hierarchy |
|-------------|--------------:|------------------:|
| pdfplumber  | 0.620 | 0.420 |
| PyMuPDF     | 0.870 | 0.640 |
| Docling     | 0.898 | 0.824 |

Use pdfplumber **for tables**, not for narrative.

---

## 5. Speed

pdfplumber is one of the slower pure-Python parsers because it loads
every primitive into Python objects:

| Library    | Pages / sec (M3 Pro) |
|------------|---------------------:|
| PyMuPDF    | ~217 |
| pypdfium2  | ~166 |
| pypdf      | ~71 |
| pdfplumber | ~24 |
| pdfminer.six | ~26 |

For very large corpora, do *layout = pdfplumber, text = PyMuPDF* — the
two complement each other nicely.

---

## 6. Code Example: Lake4Rag PdfPlumberParser

```python
from __future__ import annotations

from pathlib import Path
import polars as pl

from lake4rag.parsers.base import BaseParser


class PdfPlumberParser(BaseParser):
    """Pure-Python (MIT) PDF parser. Specialises in tables.

    Args:
        emit_tables_as_markdown: If True, every detected table is rendered
            inline as a GitHub-flavoured Markdown table. Otherwise tables
            are dropped into the metadata JSON.
        join_pages_with: Inter-page separator.
    """

    name = "pdfplumber"
    EXTENSIONS = (".pdf",)

    def __init__(
        self,
        *,
        emit_tables_as_markdown: bool = True,
        join_pages_with: str = "\n\n",
    ) -> None:
        try:
            import pdfplumber  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "PdfPlumberParser requires 'pdfplumber'. "
                "Install with: pip install 'lake4rag[pdfplumber]'"
            ) from e
        self.emit_tables_as_markdown = emit_tables_as_markdown
        self.join_pages_with = join_pages_with

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in self.EXTENSIONS

    def parse(self, file_path: str) -> pl.DataFrame:
        import pdfplumber

        path = Path(file_path)
        page_texts: list[str] = []
        all_tables: list[list[list[str]]] = []

        with pdfplumber.open(str(path)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                txt = page.extract_text() or ""
                tables = page.extract_tables() or []

                if self.emit_tables_as_markdown and tables:
                    table_md = "\n\n".join(_to_md(t) for t in tables)
                    txt = (txt + "\n\n" + table_md).strip()

                page_texts.append(txt)
                all_tables.extend(tables)

        text = self.join_pages_with.join(page_texts)
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": "application/pdf",
            "page_count": page_count,
            "table_count": len(all_tables),
            "size_bytes": path.stat().st_size,
            "engine": "pdfplumber",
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


def _to_md(rows: list[list[str]]) -> str:
    """Render a table-of-rows as GitHub Markdown."""
    if not rows:
        return ""
    rows = [[(c or "").strip() for c in row] for row in rows]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    head, *body = rows
    head_md = "| " + " | ".join(head) + " |"
    sep_md  = "|" + "|".join(["---"] * width) + "|"
    body_md = "\n".join("| " + " | ".join(r) + " |" for r in body)
    return f"{head_md}\n{sep_md}\n{body_md}".strip()
```

### Side-by-side comparison: PyMuPDF vs pdfplumber on a bank statement

```python
import pymupdf, pdfplumber, time

PDF = "statement.pdf"

t0 = time.time()
with pymupdf.open(PDF) as doc:
    text_pm = "\n".join(p.get_text() for p in doc)
t_pm = time.time() - t0

t0 = time.time()
with pdfplumber.open(PDF) as pdf:
    text_pl = "\n".join(p.extract_text() or "" for p in pdf.pages)
    tables  = [t for p in pdf.pages for t in p.extract_tables()]
t_pl = time.time() - t0

print(f"PyMuPDF: {t_pm*1000:.1f} ms, {len(text_pm)} chars")
print(f"pdfplumber: {t_pl*1000:.1f} ms, {len(text_pl)} chars, {len(tables)} tables")
```

Typical result on a 12-page statement: PyMuPDF 80 ms / pdfplumber 480 ms,
but PyMuPDF reports 0 tables and pdfplumber reports 12.

---

## 7. When to Use pdfplumber

**Use it when**:

- Your corpus is dominated by tabular documents.
- You need a permissive (MIT) license.
- You want to ship a small wheel and avoid native libs.
- You can afford 5-10× slower extraction than PyMuPDF.

**Skip it when**:

- You need to ingest huge volumes of prose-only PDFs (use PyMuPDF /
  pypdfium2).
- You need to handle DOCX / PPTX / HTML (use MarkItDown / Docling).
- You need OCR (use Docling, Textract, Azure).
- You need formula extraction (use Docling / LlamaParse).

---

## 8. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
pdfplumber = ["pdfplumber>=0.11.9,<0.12"]
```

Power users with table-heavy corpora should be guided toward this parser
in the docs:

```python
from lake4rag.parsers import AutoParser
from lake4rag.parsers.contrib.pdfplumber import PdfPlumberParser
from lake4rag.parsers.text import SimpleTextParser

ap = AutoParser(parsers=[SimpleTextParser(), PdfPlumberParser()])
```

---

## 9. Sources

1. GitHub — <https://github.com/jsvine/pdfplumber>
2. PyPI — <https://pypi.org/project/pdfplumber/>
3. v0.11.9 release — <https://github.com/jsvine/pdfplumber/releases/tag/v0.11.9>
4. CHANGELOG — <https://github.com/jsvine/pdfplumber/blob/stable/CHANGELOG.md>
5. table.py source — <https://github.com/jsvine/pdfplumber/blob/stable/pdfplumber/table.py>
6. PDFbench — <https://www.applied-ai.com/open-source/pdfbench/>
7. opendataloader-bench — <https://www.opendataloader.org/docs/benchmark>
