# UniversalParser: one parser for every common document format

Real-world corpora are messy. A typical enterprise lake contains
PDFs from contracts, DOCX from policies, PPTX from quarterly review
decks, XLSX from finance, JSON from APIs, HTML from web crawls, EPUB
from books, RTF from legacy archives, plus thousands of plain-text
notes and source-code files. Asking the user to wire one parser per
format is needless friction.

`UniversalParser` is Lake4Rag's answer: **one drop-in parser** that
handles every format below out of the box, with **graceful
degradation** when an optional dependency is missing -- and **full
BYOP override** so power users can swap any single extension's
handler without touching the rest.

## Supported formats out of the box

| Category | Extensions | Backend |
|---|---|---|
| **Plain text** | `.txt` `.md` `.markdown` `.rst` `.log` `.org` `.text` | stdlib (no deps) |
| **Source code** | `.py` `.js` `.ts` `.go` `.rs` `.java` `.kt` `.scala` `.c` `.h` `.cpp` `.cs` `.rb` `.php` `.swift` `.sh` `.sql` `.r` `.lua` `.dart` `.clj` `.ex` `.pl` `.dockerfile` `.tf` ... | stdlib + language tag in metadata |
| **Structured data** | `.csv` `.tsv` | Polars |
| | `.json` `.jsonl` `.ndjson` | stdlib |
| | `.yaml` `.yml` | PyYAML (core dep) |
| | `.toml` | stdlib `tomllib` (Py 3.11+) |
| | `.xml` | stdlib `xml.etree` |
| **Web** | `.html` `.htm` | BeautifulSoup (preferred) + stdlib fallback |
| **Office** | `.pdf` | PyMuPDF |
| | `.docx` | `docx2txt` (pure Python) |
| | `.pptx` | `python-pptx` |
| | `.xlsx` | `openpyxl` |
| **Books / publishing** | `.epub` | `ebooklib` + BeautifulSoup |
| | `.rtf` | `striprtf` |
| **Anything else** | * | UTF-8 fallback (configurable) |

Heavy / commercial parsers (`docling`, `unstructured`, AWS Textract,
Azure DI, etc.) are deliberately **not bundled** -- they remain
opt-in via the BYOP path so users keep tight control over their
dependency tree.

## Install

```bash
# Bare core: text + code + JSON / YAML / XML / CSV / TSV / TOML.
pip install lake4rag

# Add the office bundle (~25 MB total):
pip install 'lake4rag[universal]'   # adds PyMuPDF, docx2txt, python-pptx,
                                     # openpyxl, beautifulsoup4, ebooklib, striprtf

# Or pick à la carte:
pip install 'lake4rag[pdf]'         # just PyMuPDF
pip install docx2txt                # just .docx
```

When a handler's optional dep is missing, the parser raises a
**friendly** `ImportError` with the right `pip install` line.

## Usage

```python
from lake4rag import RAGPipeline, UniversalParser
from lake4rag.embedder import VoyageEmbedder
from lake4rag.sinks import NativeLakeSink

pipeline = (
    RAGPipeline(storage_uri="s3://my-corpus/lake/")
    .with_parser(UniversalParser())
    .with_embedder(VoyageEmbedder(model="voyage-2"))
    .with_sink(NativeLakeSink(engine="auto"))
)
pipeline.run_incremental_sync(source="s3://my-corpus/raw/")
```

That's it. `UniversalParser` dispatches each file to its
extension-specific handler; everything else just works.

## Strict mode

By default, `UniversalParser` is **lenient**: any unknown extension
falls back to a UTF-8 text decode (with `latin-1` fallback) and is
tagged `metadata.handler = "fallback"`. Disable that with
`strict_unknown=True` to make the parser raise on anything it
doesn't explicitly recognise:

```python
parser = UniversalParser(strict_unknown=True)
parser.parse("data.unknown_ext")
# ValueError: No handler registered for extension '.unknown_ext'
```

This is the right default for production pipelines that want loud
failures over silent ingestion of garbage.

## BYOP: replace any single handler

Need OCR for scanned PDFs but the default is fine for everything
else? Override just `.pdf`:

```python
from lake4rag.parsers import UniversalParser, HandlerResult

class MyOcrPdfHandler:
    """Custom handler that runs OCR via tesseract."""

    def __init__(self, language: str = "eng"):
        self.language = language

    def parse(self, file_path: str) -> HandlerResult:
        # Your OCR logic here ...
        text = run_tesseract(file_path, lang=self.language)
        return HandlerResult(
            text=text,
            metadata={"handler": "tesseract_ocr", "language": self.language},
        )

parser = UniversalParser()
parser.register_handler(".pdf", MyOcrPdfHandler(language="vie"))
pipeline.with_parser(parser)
```

Or pass the handler at construction time:

```python
parser = UniversalParser(handlers={
    ".pdf": MyOcrPdfHandler(),
    ".docx": MyDoclingHandler(),
})
```

## BYOP: replace the whole parser

For the deepest customisation, ignore `UniversalParser` entirely and
implement `BaseParser` from scratch -- the contract is just one
required method (see [Custom parser guide](../guides/custom-parser.md)).

## Handler protocol

A handler is anything with a `parse(file_path: str) -> HandlerResult`
method. `HandlerResult` is a tiny frozen dataclass:

```python
@dataclass(frozen=True)
class HandlerResult:
    text: str                                    # plain-text body
    metadata: dict[str, Any] = field(default_factory=dict)  # extra metadata
```

The parser merges your `metadata` dict into the document's
`metadata` JSON column alongside the framework-managed keys
(`parser`, `ext`, `size_bytes`, `source_path`).

## Subclass for radical customisation

Want to lock the parser down to a single extension, or change the
default handler set entirely? Subclass:

```python
class LegalParser(UniversalParser):
    """Specialised parser for a Vietnamese law corpus."""

    name = "legal_vn"

    def _register_defaults(self) -> None:
        # Only PDF, DOCX, and HTML -- no surprises.
        self.register_handler(".pdf", MyVietnameseLegalPdfHandler())
        self.register_handler(".docx", MyDoclingHandler())
        self.register_handler(".html", _HtmlHandler())  # built-in is fine
```

Then `pipeline.with_parser(LegalParser(strict_unknown=True))` and
the framework only ingests the three formats you actually expect --
anything else surfaces a loud error in the DLQ.

## Tradeoffs

| Pro | Con |
|---|---|
| **One import** instead of N. | Heavyweight specialised parsers (docling, OCR) still need BYOP. |
| **Graceful degradation** -- missing deps = clear `ImportError`. | The bundled office handlers are best-effort, not state-of-the-art. |
| **Per-extension override** without losing the rest. | Bundle adds ~25 MB if you install `lake4rag[universal]`. |
| Honours the BYOP contract -- subclass freely. | Doesn't OCR scans by default (intentional; install your OCR of choice). |

## Comparison with the other built-ins

| Parser | Use it when... |
|---|---|
| **`UniversalParser`** (recommended default) | You want one parser that handles every common format with sane defaults. |
| `SimpleTextParser` | You ingest only `.txt` / `.md` / `.rst` and want zero deps. |
| `FastPDFParser` | You ingest only PDFs and want a focused class. |
| `AutoParser` | You want to chain multiple `BaseParser` instances by extension (the new default chain ends with `UniversalParser`). |
| **Your custom subclass** | You have weird formats, custom OCR, or domain-specific extraction needs. |

## See also

* [Custom parser guide](../guides/custom-parser.md) -- write a `BaseParser` subclass from scratch.
* [Parser module](parser.md) -- the BYOP contract overview.
* [`lake4rag.parsers.UniversalParser`](../api/reference.md) -- API reference.
