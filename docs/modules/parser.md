# Parser module (BYOP)

Lake4Rag deliberately does **not** ship deep PDF / DOCX / OCR support. Instead it adopts a "Bring Your Own Parser" (BYOP) architecture: parsers obey a tiny contract and you plug in whichever heavy library suits the file types you actually have.

## The contract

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

That is the *entire* surface. Implement `parse`, return a 3-column Polars DataFrame, and you are done.

## Built-ins

| Class | What it does | Extra dep |
|---|---|---|
| `SimpleTextParser` | UTF-8 / Latin-1 fallback for `.txt`, `.md`, `.markdown`, `.rst`, `.log`. | None. |
| `FastPDFParser` | Plain-text extraction from PDFs via PyMuPDF (`fitz`). No OCR, no layout reconstruction. | `pip install lake4rag[pdf]` |
| `AutoParser` | Dispatches by extension across a list of registered parsers. Used by the pipeline by default. | None. |

## Why so little?

The "right" PDF parser depends on your domain:

- Simple memos? `FastPDFParser` is fine.
- Multi-column scientific papers with figures? `docling` or `unstructured`.
- Scanned legal contracts? AWS Textract / Azure Document Intelligence.
- Bilingual government PDFs with funky encodings? Probably your in-house pipeline.

If Lake4Rag bundled all of those, it would weigh several gigabytes and pull PyTorch into every install. Instead, the framework stays slim and you bring exactly what you need.

## Example: a docling-based parser

```python
from lake4rag.parsers import BaseParser
import polars as pl
from docling.document_converter import DocumentConverter   # heavy user dep

class DoclingParser(BaseParser):
    name = "docling"

    def __init__(self):
        self._converter = DocumentConverter()

    def supports(self, file_path: str) -> bool:
        return file_path.lower().endswith((".pdf", ".docx"))

    def parse(self, file_path: str) -> pl.DataFrame:
        result = self._converter.convert(file_path)
        markdown = result.document.export_to_markdown()
        return pl.DataFrame(
            {
                "doc_id":   [file_path],
                "raw_text": [markdown],
                "metadata": [self._encode_meta(
                    {"parser": self.name, "n_pages": len(result.document.pages)}
                )],
            },
            schema=self.OUTPUT_SCHEMA,
        )

pipeline.with_parser(DoclingParser())
```

The framework now happily processes those PDFs through Polars / Delta / your sink with no further changes.

## Multiple parsers via `AutoParser`

Need different parsers per extension? Compose them with `AutoParser`:

```python
from lake4rag.parsers import AutoParser, SimpleTextParser

pipeline.with_parser(
    AutoParser(parsers=[
        SimpleTextParser(),
        DoclingParser(),         # custom, beefy
    ])
)
```

`AutoParser` walks the list and uses the first parser whose `.supports(file_path)` returns `True`. Files that nobody claims are skipped (a warning is logged).

## Returning multiple "documents" from one file

`parse()` is allowed to return *multiple rows* (e.g. one per page, or one per attached email). Each row becomes one Bronze document with its own `doc_id`. This is the right pattern when a single source file logically contains many independent documents.

```python
return pl.DataFrame(
    {
        "doc_id":   [f"{file_path}#page-{i}" for i in range(n_pages)],
        "raw_text": page_texts,
        "metadata": [self._encode_meta({"page": i}) for i in range(n_pages)],
    },
    schema=self.OUTPUT_SCHEMA,
)
```

## What the framework does on top of your parser

1. Computes `content_hash = sha256(NFC-normalised(raw_text))`.
2. MERGEs into Bronze keyed by `doc_id` -- updating only changed docs.
3. Carries your `metadata` JSON through Silver and Gold unchanged, so it is available at query time in the sink.

You don't need to compute hashes, manage versions, or worry about dedup. Lake4Rag handles all of that.
