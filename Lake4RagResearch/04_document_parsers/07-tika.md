# Apache Tika — The Java-Powered, Apache 2.0-Licensed Universal Parser

> **TL;DR.** Apache Tika has parsed *everything* for over a decade —
> 1 600+ file formats, all Apache 2.0, battle-tested by the world's
> intelligence agencies and search engines. The catch: it is **Java**.
> You either run a Tika REST server alongside your Python code or use
> the `tika-python` / `tika-client` wrappers that boot a JVM in the
> background. Lake4Rag should treat Tika as the **enterprise opt-in**:
> heavy infrastructure, but unmatched format coverage and license clarity.

- **Project**: <https://tika.apache.org/>
- **GitHub**: <https://github.com/apache/tika>
- **Python wrapper #1**: <https://github.com/chrismattmann/tika-python> (`pip install tika`)
- **Python wrapper #2 (modern)**: <https://github.com/stumpylog/tika-client> (`pip install tika-client`)
- **Latest server version**: **3.3.0** (released 2026-03-18)
- **License**: **Apache-2.0** (perfect compatibility)
- **Runtime**: Java 11+ on the host

---

## 1. What Makes Tika Special

Apache Tika has been around since **2007**. It is the parsing layer
behind:

- Apache Solr / Elasticsearch (document ingestion).
- Many e-discovery / forensics suites.
- The Internet Archive's full-text indexing pipeline.
- Numerous government and intelligence document-processing systems.

Its key claim is **format breadth**:

> Tika detects and extracts metadata and text from over **1 600** file
> formats — PDF, DOCX, PPTX, XLSX, ODT, EPUB, RTF, HTML, XML, MOBI,
> CHM, JPEG, TIFF, PSD, AutoCAD, NetCDF, FITS, PCAP, MachO, Matroska,
> MP3, FLAC, MP4, AVI, MIDI, RAR, 7z, JAR, EML, MBOX, MSG ... essentially
> anything you can imagine.

No other open-source parser comes close. Even `unstructured`'s "25+
formats" looks tiny next to Tika.

---

## 2. License Story

| Component                | License |
|--------------------------|---------|
| Apache Tika server (`.jar`) | Apache-2.0 |
| `tika-python` wrapper       | Apache-2.0 |
| `tika-client` (modern)      | MPL-2.0 |
| OpenJDK runtime             | GPL-2.0 with Classpath Exception (effectively permissive) |

For a Lake4Rag user this is **the cleanest license story** of any parser:
everything is Apache-compatible.

---

## 3. Two Python Bindings

### `tika-python` (chrismattmann/tika-python)

The original wrapper. **Latest: 3.1.0** (March 2025).

```bash
pip install tika
```

Behaviour:

- On first call, downloads `tika-server-standard-3.x.x.jar` to
  `~/.tika`.
- Spawns a JVM and runs the server on `localhost:9998`.
- All Python calls become HTTP requests to that server.
- The server lifetime matches your Python process.

Pros: Fully self-managed, works out of the box.
Cons: Pulls a big jar at runtime; needs Java 11 installed; slower cold
start.

### `tika-client` (stumpylog/tika-client)

Modern alternative. **Latest: 0.11.0** (March 2026).

```bash
pip install tika-client
```

Behaviour:

- **Does not** start a server — assumes one is already running.
- Pure HTTP client built on `httpx`.
- Streams files instead of buffering in memory.
- Full type hints; only supports Tika ≥ 2.0.

Pros: Smaller, async-friendly, type-safe, container-friendly.
Cons: You have to start the Tika server yourself (Docker, sidecar,
kubernetes service, ...).

For a production Lake4Rag deployment **`tika-client` + a sidecar
container** is the right choice. For local development `tika-python`
is more convenient.

---

## 4. Running the Tika Server in Docker

```yaml
services:
  tika:
    image: apache/tika:3.3.0.0-full
    ports:
      - "9998:9998"
    environment:
      - JAVA_OPTS=-Xms512m -Xmx2g
```

Memory tuning matters: large PDFs and PSD files can push the JVM heap.
2 GB is a sane default for RAG workloads.

The `-full` image also bundles Tesseract OCR, which means Tika can
extract text from scanned documents and image files transparently.

---

## 5. Code Example: Lake4Rag TikaParser

```python
from __future__ import annotations

import os
from pathlib import Path
import polars as pl

from lake4rag.parsers.base import BaseParser


class TikaParser(BaseParser):
    """Universal parser via Apache Tika REST server.

    Uses `tika-client` (lightweight, no JVM management) and assumes a
    Tika server is reachable at TIKA_URL (default http://localhost:9998).

    Args:
        tika_url: Base URL of the Tika server.
        timeout_s: HTTP timeout per request.
    """

    name = "tika"

    def __init__(
        self,
        *,
        tika_url: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        try:
            from tika_client import TikaClient  # type: ignore
        except ImportError as e:
            raise ImportError(
                "TikaParser requires 'tika-client'. "
                "Install with: pip install 'lake4rag[tika]'  "
                "and run an Apache Tika server (apache/tika:3.x docker image)."
            ) from e

        self._tika_url = tika_url or os.environ.get("TIKA_URL", "http://localhost:9998")
        self._client = TikaClient(tika_url=self._tika_url, timeout=timeout_s)

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        with path.open("rb") as fh:
            result = self._client.tika.as_text.from_buffer(buffer=fh, mime_type=None)

        text = (result.content or "").strip()
        tika_meta = dict(result.metadata or {})

        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": tika_meta.get("Content-Type", "application/octet-stream"),
            "engine": "apache-tika",
            "engine_version": tika_meta.get("X-TIKA:Parsed-By", "unknown"),
            "size_bytes": path.stat().st_size,
            "language":   tika_meta.get("language"),
            "page_count": _maybe_int(tika_meta.get("xmpTPg:NPages")),
            "title":      tika_meta.get("dc:title") or tika_meta.get("title"),
            "author":     tika_meta.get("Author") or tika_meta.get("creator"),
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


def _maybe_int(v):
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None
```

### Bonus: get JSON / RMETA output (richer metadata)

```python
result = client.tika.rmeta.as_json.from_file(path)
for chunk in result:
    print(chunk["X-TIKA:content"][:200])
```

---

## 6. Speed

Tika is *not* the fastest extractor — there is HTTP overhead, JVM
startup, and the JVM is competing with your Python heap. Reasonable
expectations on a single 4-CPU container:

| Format       | Pages or items / sec |
|--------------|---------------------:|
| PDF (text)    | ~30 |
| DOCX          | ~40 |
| HTML          | ~80 |
| PNG with OCR  | ~1   |
| EML (no attachments) | ~200 |
| MP4 metadata  | ~500 |

For pure throughput on PDFs, PyMuPDF beats Tika by an order of
magnitude. Tika's value is **breadth and reliability**, not speed.

---

## 7. Quality

For prose extraction Tika is comparable to PyMuPDF (it uses Apache
PDFBox, a different but mature engine). For tables it is weaker than
pdfplumber; for layout it is weaker than Docling. The differentiator is
the long tail of weird formats:

- **`.eml` and `.mbox`** with attachments → Tika unwraps everything.
- **`.psd` / `.ai`** → Tika extracts layer names and text.
- **`.dwg` AutoCAD** → Tika extracts metadata and embedded text.
- **`.fits`** scientific images → Tika extracts header card values.
- **`.pcap`** network captures → Tika extracts packet metadata.

For an enterprise that has to ingest "everything in this S3 bucket",
Tika is the only realistic answer.

---

## 8. When to Use Tika

**Use it when**:

- You ingest **truly heterogeneous** corpora (>20 distinct formats).
- You already run JVMs in production.
- You need solid metadata extraction (EXIF, ID3, MS Office props,
  XMP, ePub OPF).
- You need an **air-gapped, on-prem, Apache 2.0** parser.
- You want to leverage Tika's hundreds of language detectors and
  encoding sniffers.

**Avoid Tika when**:

- You only do PDFs (PyMuPDF or pypdfium2 are 10× faster and lighter).
- You want a Python-only deployment (no Java).
- You're on serverless and cold-starting JVMs is a deal-breaker.

---

## 9. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
tika = ["tika-client>=0.11,<1.0"]
```

Document the **system requirement** (a running Tika server) prominently:

> `lake4rag[tika]` installs the client. You must run an Apache Tika
> server separately. The simplest option is the official Docker image:
> `docker run -p 9998:9998 apache/tika:3.3.0.0-full`

A future Lake4Rag release could ship a small `lake4rag-tika-launcher`
helper that boots a Tika container if Docker is available — useful for
demos but out of scope for the core library.

---

## 10. Sources

1. Tika homepage — <https://tika.apache.org/>
2. Tika 3.1.0 release — <https://tika.apache.org/3.1.0/>
3. CHANGES 3.3.0 — <https://downloads.apache.org/tika/3.3.0/CHANGES-3.3.0.txt>
4. tika-python — <https://github.com/chrismattmann/tika-python>
5. tika-client — <https://github.com/stumpylog/tika-client>
6. PyPI tika — <https://pypi.org/project/tika/>
7. PyPI tika-client — <https://pypi.org/project/tika-client/>
8. Docker images — <https://hub.docker.com/r/apache/tika>
