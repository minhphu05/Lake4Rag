# UniversalParser: một parser cho mọi định dạng tài liệu phổ biến

Corpora trong thực tế lộn xộn. Một enterprise lake điển hình chứa PDF từ hợp đồng, DOCX từ chính sách, PPTX từ slides review hàng quý, XLSX từ tài chính, JSON từ API, HTML từ web crawl, EPUB từ sách, RTF từ archive cũ, cộng với hàng ngàn file text và source code. Bắt user phải dây từng parser cho từng format là friction không cần thiết.

`UniversalParser` là câu trả lời của Lake4Rag: **một parser cắm vào dùng được ngay** xử lý mọi format dưới đây out of the box, với **graceful degradation** khi optional dependency thiếu — và **full BYOP override** nên power users có thể swap handler của bất kỳ extension nào mà không động vào phần còn lại.

## Format hỗ trợ ngay

| Loại | Extensions | Backend |
|---|---|---|
| **Text thuần** | `.txt` `.md` `.markdown` `.rst` `.log` `.org` `.text` | stdlib (no deps) |
| **Source code** | `.py` `.js` `.ts` `.go` `.rs` `.java` `.kt` `.scala` `.c` `.h` `.cpp` `.cs` `.rb` `.php` `.swift` `.sh` `.sql` `.r` `.lua` `.dart` `.clj` `.ex` `.pl` `.dockerfile` `.tf` ... | stdlib + tag language trong metadata |
| **Structured data** | `.csv` `.tsv` | Polars |
| | `.json` `.jsonl` `.ndjson` | stdlib |
| | `.yaml` `.yml` | PyYAML (core dep) |
| | `.toml` | stdlib `tomllib` (Py 3.11+) |
| | `.xml` | stdlib `xml.etree` |
| **Web** | `.html` `.htm` | BeautifulSoup (ưu tiên) + stdlib fallback |
| **Office** | `.pdf` | PyMuPDF |
| | `.docx` | `docx2txt` (pure Python) |
| | `.pptx` | `python-pptx` |
| | `.xlsx` | `openpyxl` |
| **Books / publishing** | `.epub` | `ebooklib` + BeautifulSoup |
| | `.rtf` | `striprtf` |
| **Bất cứ thứ gì khác** | * | UTF-8 fallback (configurable) |

Parsers nặng / commercial (`docling`, `unstructured`, AWS Textract, Azure DI, v.v.) **cố ý không bundled** — chúng vẫn opt-in qua BYOP path nên users giữ kiểm soát chặt chẽ trên dependency tree.

## Cài đặt

```bash
# Core trần: text + code + JSON / YAML / XML / CSV / TSV / TOML.
pip install lake4rag

# Thêm bundle office (~25 MB total):
pip install 'lake4rag[universal]'   # thêm PyMuPDF, docx2txt, python-pptx,
                                     # openpyxl, beautifulsoup4, ebooklib, striprtf

# Hoặc à la carte:
pip install 'lake4rag[pdf]'         # chỉ PyMuPDF
pip install docx2txt                # chỉ .docx
```

Khi optional dep của một handler thiếu, parser raise một `ImportError` **thân thiện** với đúng dòng `pip install`.

## Sử dụng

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

Vậy thôi. `UniversalParser` dispatch mỗi file tới handler theo extension; mọi thứ còn lại tự work.

## Strict mode

Mặc định, `UniversalParser` là **lenient**: bất kỳ extension không biết fall back về UTF-8 text decode (kèm `latin-1` fallback) và được tag `metadata.handler = "fallback"`. Tắt với `strict_unknown=True` để parser raise trên bất cứ thứ gì nó không nhận diện rõ:

```python
parser = UniversalParser(strict_unknown=True)
parser.parse("data.unknown_ext")
# ValueError: No handler registered for extension '.unknown_ext'
```

Đây là default đúng cho production pipelines muốn loud failure thay vì silent ingestion rác.

## BYOP: thay handler đơn lẻ

Cần OCR cho PDF scanned nhưng default OK cho mọi thứ khác? Override chỉ `.pdf`:

```python
from lake4rag.parsers import UniversalParser, HandlerResult

class MyOcrPdfHandler:
    """Custom handler chạy OCR qua tesseract."""

    def __init__(self, language: str = "vie"):
        self.language = language

    def parse(self, file_path: str) -> HandlerResult:
        text = run_tesseract(file_path, lang=self.language)
        return HandlerResult(
            text=text,
            metadata={"handler": "tesseract_ocr", "language": self.language},
        )

parser = UniversalParser()
parser.register_handler(".pdf", MyOcrPdfHandler(language="vie"))
pipeline.with_parser(parser)
```

Hoặc truyền handler ở construction time:

```python
parser = UniversalParser(handlers={
    ".pdf": MyOcrPdfHandler(),
    ".docx": MyDoclingHandler(),
})
```

## BYOP: thay toàn bộ parser

Cho customisation sâu nhất, ignore `UniversalParser` hoàn toàn và implement `BaseParser` từ scratch — contract chỉ một method bắt buộc (xem [Custom parser guide](../guides/custom-parser.md)).

## Handler protocol

Một handler là bất cứ thứ gì có method `parse(file_path: str) -> HandlerResult`. `HandlerResult` là frozen dataclass nhỏ:

```python
@dataclass(frozen=True)
class HandlerResult:
    text: str                                    # text body
    metadata: dict[str, Any] = field(default_factory=dict)  # extra metadata
```

Parser merge `metadata` dict của bạn vào cột metadata JSON của document cùng với keys framework-managed (`parser`, `ext`, `size_bytes`, `source_path`).

## Subclass cho customisation triệt để

Muốn lock parser xuống một extension duy nhất, hoặc đổi default handler set hoàn toàn? Subclass:

```python
class LegalParser(UniversalParser):
    """Parser specialised cho corpus luật Việt Nam."""

    name = "legal_vn"

    def _register_defaults(self) -> None:
        # Chỉ PDF, DOCX, và HTML -- không bất ngờ.
        self.register_handler(".pdf", MyVietnameseLegalPdfHandler())
        self.register_handler(".docx", MyDoclingHandler())
        self.register_handler(".html", _HtmlHandler())  # built-in OK
```

Rồi `pipeline.with_parser(LegalParser(strict_unknown=True))` và framework chỉ ingest 3 formats bạn thực sự expect — bất cứ thứ gì khác surface error loud trong DLQ.

## Tradeoffs

| Pro | Con |
|---|---|
| **Một import** thay vì N. | Specialised parsers nặng (docling, OCR) vẫn cần BYOP. |
| **Graceful degradation** — deps thiếu = `ImportError` rõ ràng. | Bundled office handlers là best-effort, không state-of-the-art. |
| **Override per-extension** không mất phần còn lại. | Bundle thêm ~25 MB nếu cài `lake4rag[universal]`. |
| Honour BYOP contract — subclass tự do. | Không OCR scans mặc định (cố ý; cài OCR theo lựa chọn). |

## So sánh với built-ins khác

| Parser | Dùng khi... |
|---|---|
| **`UniversalParser`** (recommended default) | Bạn muốn một parser xử lý mọi format phổ biến với sane defaults. |
| `SimpleTextParser` | Bạn ingest chỉ `.txt` / `.md` / `.rst` và muốn zero deps. |
| `FastPDFParser` | Bạn ingest chỉ PDFs và muốn class focused. |
| `AutoParser` | Bạn muốn chain nhiều `BaseParser` instances theo extension (chain mặc định mới kết thúc với `UniversalParser`). |
| **Custom subclass của bạn** | Bạn có format kỳ lạ, custom OCR, hoặc nhu cầu extraction domain-specific. |
