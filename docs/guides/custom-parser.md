# Guide: writing a custom parser (BYOP)

This guide walks through building a custom parser end-to-end. It covers:

- The `BaseParser` contract.
- A worked example using [`docling`](https://github.com/DS4SD/docling) for layout-aware PDFs.
- Integration with `AutoParser`.
- Testing your parser.
- Pitfalls to avoid.

## 1. The contract (recap)

Lake4Rag's parser surface is:

```python
from abc import ABC, abstractmethod
import polars as pl

class BaseParser(ABC):
    name: str = "base"
    OUTPUT_SCHEMA = {
        "doc_id":   pl.Utf8,
        "raw_text": pl.Utf8,
        "metadata": pl.Utf8,    # JSON-encoded
    }

    @abstractmethod
    def parse(self, file_path: str) -> pl.DataFrame: ...

    def supports(self, file_path: str) -> bool: ...   # optional
```

That is it. Lake4Rag will not poke at any other method.

## 2. Why subclass instead of editing the framework?

Because parsing is a **swamp**, and the swamp keeps shifting:

- Different domains need different libraries (`docling`, `unstructured`, `Textract`, custom OCR, ...).
- Those libraries are *huge* (PyTorch, OCR models, ...). Bundling them would balloon Lake4Rag from ~50 MB to several GB.
- Library APIs change frequently. Pinning them inside a framework is a maintenance trap.

Keeping parsing user-side means you upgrade `docling` to v3.0 on your schedule, not when we ship Lake4Rag v0.5.

## 3. A docling-based parser

```python
# my_project/parsers/docling_parser.py
from __future__ import annotations
import polars as pl
from lake4rag.parsers import BaseParser
from docling.document_converter import DocumentConverter   # YOUR dep, not Lake4Rag's


class DoclingParser(BaseParser):
    """Layout-aware PDF / DOCX parser based on docling."""

    name = "docling"

    EXTENSIONS = (".pdf", ".docx", ".pptx")

    def __init__(self, *, ocr_fallback: bool = False):
        self._converter = DocumentConverter()
        self._ocr_fallback = ocr_fallback

    def supports(self, file_path: str) -> bool:
        return file_path.lower().endswith(self.EXTENSIONS)

    def parse(self, file_path: str) -> pl.DataFrame:
        result = self._converter.convert(file_path)
        markdown = result.document.export_to_markdown()
        meta = {
            "parser":   self.name,
            "n_pages":  len(result.document.pages),
            "ext":      file_path.rsplit(".", 1)[-1].lower(),
            "ocr_used": self._ocr_fallback,
        }
        return pl.DataFrame(
            {
                "doc_id":   [file_path],
                "raw_text": [markdown],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
```

Plug it in:

```python
from my_project.parsers.docling_parser import DoclingParser

pipeline.with_parser(DoclingParser())
```

## 4. Composing with the built-ins

If your corpus is mixed (some PDFs, some plain text, some DOCX), use `AutoParser`:

```python
from lake4rag.parsers import AutoParser, SimpleTextParser
from my_project.parsers.docling_parser import DoclingParser

pipeline.with_parser(
    AutoParser(parsers=[
        SimpleTextParser(),                # cheap, for .txt / .md
        DoclingParser(),                   # heavy, for .pdf / .docx / .pptx
    ])
)
```

`AutoParser` walks the list and picks the first parser whose `.supports(...)` returns `True`. Files no parser claims are skipped (a warning is logged).

## 5. Returning multiple "documents" from one file

Sometimes a single source file logically contains many documents -- e.g. an `.mbox` archive with many emails, or a PDF where each page should be embedded separately. Return one row per logical doc:

```python
def parse(self, file_path: str) -> pl.DataFrame:
    pages = self._extract_pages(file_path)
    return pl.DataFrame(
        {
            "doc_id":   [f"{file_path}#page-{i}" for i, _ in enumerate(pages)],
            "raw_text": [p.text for p in pages],
            "metadata": [self._encode_meta({"page": i, "n_words": len(p.text.split())})
                         for i in range(len(pages))],
        },
        schema=self.OUTPUT_SCHEMA,
    )
```

## 6. Testing your parser

```python
# tests/test_docling_parser.py
from my_project.parsers.docling_parser import DoclingParser
from lake4rag.utils.schemas import PARSER_OUTPUT_SCHEMA, validate_schema


def test_docling_parser_returns_canonical_schema():
    df = DoclingParser().parse("tests/fixtures/sample.pdf")
    validate_schema(df, PARSER_OUTPUT_SCHEMA, where="docling")
    assert df.height >= 1
    assert df["raw_text"][0]
```

That's the minimum bar: did your parser produce a DataFrame Lake4Rag can ingest?

## 7. Pitfalls to avoid

**Don't**:

- Mutate or normalise the text (Lake4Rag's `PolarsProcessor` does whitespace cleanup vectorially).
- Compute hashes (Lake4Rag does that during the Bronze MERGE).
- Crash the entire batch on one bad file -- raise a specific exception. Lake4Rag isolates per-file failures and records them in `SyncReport.errors`.

**Do**:

- Set `name` to something descriptive (it shows up in Bronze metadata and in logs).
- Honour `EXTENSIONS` / `supports()` so `AutoParser` can dispatch correctly.
- Stick to the canonical schema. Use `self._validate(df)` if you want a runtime check.

## 8. Sharing your parser

If your parser is broadly useful (e.g. "Vietnamese government PDF" with all its quirks), publish it as a separate package (`lake4rag-vn-gov-parser`) and link from the [Lake4Rag README](https://github.com/lake4rag/lake4rag). The framework deliberately stays slim -- the ecosystem grows around it.
