# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Universal parser -- one entry point for every common document format.

``UniversalParser`` ships with a curated set of per-extension handlers
that together cover the long tail of documents an enterprise corpus
sees in practice:

* **Plain text & code**      -- ``.txt`` ``.md`` ``.markdown`` ``.rst``
                                ``.log`` ``.org`` ``.py`` ``.js`` ``.ts``
                                ``.go`` ``.rs`` ``.java`` ``.c`` ``.cpp``
                                ``.sh`` ``.sql`` ...
* **Structured data**        -- ``.csv`` ``.tsv`` ``.json`` ``.yaml``
                                ``.yml`` ``.xml`` ``.toml``
* **Web**                    -- ``.html`` ``.htm``
* **Office (lightweight)**   -- ``.pdf`` ``.docx`` ``.pptx`` ``.xlsx``
* **Books / publishing**     -- ``.epub`` ``.rtf``

**Every heavy dependency is optional.** A bare ``pip install lake4rag``
gets you the stdlib-only handlers (text, code, JSON, YAML via PyYAML,
XML, CSV/TSV via Polars). Enable the rest with::

    pip install 'lake4rag[universal]'      # adds docx2txt, openpyxl,
                                            # python-pptx, beautifulsoup4,
                                            # striprtf, ebooklib

When a handler's optional dep is missing, the parser raises a
**friendly** ``ImportError`` pointing at the right ``pip install``
line -- the user always gets actionable guidance.

The whole point: drop in **one** parser and stop worrying about file
types. Need surgical control? Subclass ``BaseParser`` directly (BYOP)
or :meth:`register_handler` to override a single extension::

    parser = UniversalParser()
    parser.register_handler(".pdf", MyOcrPdfHandler())  # OCR for scanned PDFs
    pipeline.with_parser(parser)
"""

from __future__ import annotations

import json as _json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser as _StdLibHTMLParser
from pathlib import Path
from typing import Any, ClassVar, Protocol

import polars as pl

from lake4rag.parsers.base import BaseParser
from lake4rag.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Handler protocol
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HandlerResult:
    """What an extension handler returns to ``UniversalParser``."""

    text: str
    """The extracted plain-text body."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Handler-specific extra metadata to merge into the doc's
    ``metadata`` JSON column (e.g. ``page_count``, ``slide_count``,
    ``language``)."""


class ExtensionHandler(Protocol):
    """Tiny contract for a per-extension document handler.

    Handlers can be plain functions ``(file_path) -> HandlerResult`` or
    classes implementing this protocol -- ``UniversalParser`` accepts
    either.
    """

    def parse(self, file_path: str) -> HandlerResult: ...


# ---------------------------------------------------------------------------
# UniversalParser
# ---------------------------------------------------------------------------
class UniversalParser(BaseParser):
    """One parser for every common document format.

    Args:
        handlers: Optional mapping of file extension (lowercase, with
            leading dot) to a custom :class:`ExtensionHandler`. Wins
            over the built-in defaults.
        fallback_encoding: Encoding tried first when no handler is
            registered for a file extension. Falls back to ``latin-1``
            on UnicodeDecodeError.
        strict_unknown: When True, unknown extensions raise
            ``ValueError``. Default False -- the parser falls back to
            a best-effort UTF-8 decode and tags the result with
            ``parser.fallback=True`` in metadata.
    """

    name = "universal"

    # Sentinels used so we can tell "user explicitly registered" from
    # "default ships handler for this extension".
    _BUILTIN_HANDLER_KEYS: ClassVar[set[str]] = set()

    def __init__(
        self,
        *,
        handlers: dict[str, ExtensionHandler] | None = None,
        fallback_encoding: str = "utf-8",
        strict_unknown: bool = False,
    ) -> None:
        self.fallback_encoding = fallback_encoding
        self.strict_unknown = strict_unknown
        self._handlers: dict[str, ExtensionHandler] = {}
        self._register_defaults()
        if handlers:
            for ext, h in handlers.items():
                self.register_handler(ext, h)

    # ------------------------------------------------------------------
    # Public BaseParser surface
    # ------------------------------------------------------------------
    def supports(self, file_path: str) -> bool:
        if self.strict_unknown:
            return Path(file_path).suffix.lower() in self._handlers
        return True  # fallback handler claims everything else

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        ext = path.suffix.lower()
        handler = self._handlers.get(ext)

        if handler is None:
            if self.strict_unknown:
                raise ValueError(
                    f"No handler registered for extension {ext!r} "
                    f"(file: {file_path}). Registered: {sorted(self._handlers)}"
                )
            handler = _FallbackHandler(self.fallback_encoding)

        result = handler.parse(file_path)
        return self._to_dataframe(path, ext, result)

    # ------------------------------------------------------------------
    # Handler management API (BYOP-friendly)
    # ------------------------------------------------------------------
    def register_handler(self, ext: str, handler: ExtensionHandler) -> None:
        """Register / replace the handler for ``ext`` (e.g. ``".pdf"``)."""
        if not ext.startswith("."):
            raise ValueError(f"extension must start with '.', got {ext!r}")
        self._handlers[ext.lower()] = handler

    def unregister_handler(self, ext: str) -> None:
        """Remove the handler for ``ext`` (no-op if absent)."""
        self._handlers.pop(ext.lower(), None)

    def supported_extensions(self) -> list[str]:
        """Return the sorted list of registered extensions."""
        return sorted(self._handlers.keys())

    def get_handler(self, ext: str) -> ExtensionHandler | None:
        """Return the registered handler for ``ext`` (or ``None``)."""
        return self._handlers.get(ext.lower())

    # ------------------------------------------------------------------
    # Defaults
    # ------------------------------------------------------------------
    def _register_defaults(self) -> None:
        text = _TextHandler()
        for ext in (
            ".txt",
            ".md",
            ".markdown",
            ".rst",
            ".log",
            ".org",
            ".text",
        ):
            self.register_handler(ext, text)

        # Source-code files: same body as text, but tagged so embedders /
        # downstream consumers can apply code-aware chunkers if they want.
        code = _CodeHandler()
        for ext in (
            ".py",
            ".pyw",
            ".pyi",
            ".js",
            ".jsx",
            ".mjs",
            ".cjs",
            ".ts",
            ".tsx",
            ".go",
            ".rs",
            ".java",
            ".kt",
            ".scala",
            ".c",
            ".h",
            ".cpp",
            ".hpp",
            ".cc",
            ".cs",
            ".rb",
            ".php",
            ".swift",
            ".sh",
            ".bash",
            ".zsh",
            ".fish",
            ".sql",
            ".r",
            ".lua",
            ".dart",
            ".clj",
            ".cljs",
            ".ex",
            ".exs",
            ".pl",
            ".vim",
            ".dockerfile",
            ".tf",
        ):
            self.register_handler(ext, code)

        # Structured data
        self.register_handler(".csv", _DelimitedHandler(separator=","))
        self.register_handler(".tsv", _DelimitedHandler(separator="\t"))
        self.register_handler(".json", _JsonHandler())
        self.register_handler(".jsonl", _JsonLinesHandler())
        self.register_handler(".ndjson", _JsonLinesHandler())
        self.register_handler(".yaml", _YamlHandler())
        self.register_handler(".yml", _YamlHandler())
        self.register_handler(".toml", _TomlHandler())
        self.register_handler(".xml", _XmlHandler())

        # Web
        html = _HtmlHandler()
        self.register_handler(".html", html)
        self.register_handler(".htm", html)

        # Office (every one is lazy-imported; they raise on use, not on
        # parser construction).
        self.register_handler(".pdf", _PdfHandler())
        self.register_handler(".docx", _DocxHandler())
        self.register_handler(".pptx", _PptxHandler())
        self.register_handler(".xlsx", _XlsxHandler())

        # Books / publishing
        self.register_handler(".epub", _EpubHandler())
        self.register_handler(".rtf", _RtfHandler())

    # ------------------------------------------------------------------
    # DataFrame construction
    # ------------------------------------------------------------------
    def _to_dataframe(
        self,
        path: Path,
        ext: str,
        result: HandlerResult,
    ) -> pl.DataFrame:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0

        meta: dict[str, Any] = {
            "parser": self.name,
            "ext": ext.lstrip("."),
            "size_bytes": size,
            "source_path": str(path.resolve()),
        }
        meta.update(result.metadata)

        df = pl.DataFrame(
            {
                "doc_id": [str(path.resolve())],
                "raw_text": [result.text],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)


# ===========================================================================
# Built-in handlers (kept private to the module)
# ===========================================================================
def _read_text_smart(path: Path, encoding: str = "utf-8") -> str:
    """Read a text file with a sensible encoding fallback chain."""
    raw = path.read_bytes()
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:
        try:
            return raw.decode("utf-8", errors="replace")
        except Exception:
            return raw.decode("latin-1", errors="replace")


class _TextHandler:
    """Plain-text reader."""

    def parse(self, file_path: str) -> HandlerResult:
        text = _read_text_smart(Path(file_path))
        return HandlerResult(text=text, metadata={"handler": "text"})


class _CodeHandler:
    """Source-code reader -- same body as text, tagged ``handler=code``."""

    def parse(self, file_path: str) -> HandlerResult:
        path = Path(file_path)
        text = _read_text_smart(path)
        return HandlerResult(
            text=text,
            metadata={
                "handler": "code",
                "language": _guess_language(path.suffix.lower()),
                "lines": text.count("\n") + 1,
            },
        )


_LANG_BY_EXT = {
    ".py": "python",
    ".pyw": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".scala": "scala",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".fish": "fish",
    ".sql": "sql",
    ".r": "r",
    ".lua": "lua",
    ".dart": "dart",
    ".clj": "clojure",
    ".cljs": "clojure",
    ".ex": "elixir",
    ".exs": "elixir",
    ".pl": "perl",
    ".vim": "vim",
    ".dockerfile": "dockerfile",
    ".tf": "terraform",
}


def _guess_language(ext: str) -> str:
    return _LANG_BY_EXT.get(ext, "unknown")


class _DelimitedHandler:
    """CSV / TSV reader using Polars (fast, handles huge files)."""

    def __init__(self, *, separator: str = ","):
        self.separator = separator

    def parse(self, file_path: str) -> HandlerResult:
        try:
            df = pl.read_csv(file_path, separator=self.separator, infer_schema_length=100)
        except Exception:
            # Fallback: read raw text. Better to ingest something than nothing.
            return HandlerResult(
                text=_read_text_smart(Path(file_path)),
                metadata={"handler": "delimited", "fallback": True},
            )
        # Render as a compact tab-aligned text block so the LLM downstream
        # gets a readable table.
        text = df.write_csv(separator=self.separator).rstrip()
        return HandlerResult(
            text=text,
            metadata={
                "handler": "delimited",
                "separator": self.separator,
                "n_rows": df.height,
                "n_cols": df.width,
                "columns": df.columns,
            },
        )


class _JsonHandler:
    """JSON reader -- pretty-prints + flattens for embedding-friendly output."""

    def parse(self, file_path: str) -> HandlerResult:
        raw = _read_text_smart(Path(file_path))
        try:
            obj = _json.loads(raw)
        except _json.JSONDecodeError as e:
            return HandlerResult(
                text=raw,
                metadata={"handler": "json", "parse_error": str(e), "fallback": True},
            )
        text = _json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False)
        return HandlerResult(
            text=text,
            metadata={
                "handler": "json",
                "top_level_type": type(obj).__name__,
                "n_keys": len(obj) if isinstance(obj, dict) else None,
                "n_items": len(obj) if isinstance(obj, list) else None,
            },
        )


class _JsonLinesHandler:
    """One-JSON-per-line files (.jsonl / .ndjson)."""

    def parse(self, file_path: str) -> HandlerResult:
        path = Path(file_path)
        lines = []
        valid = 0
        invalid = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = _json.loads(line)
                lines.append(_json.dumps(obj, ensure_ascii=False))
                valid += 1
            except _json.JSONDecodeError:
                lines.append(line)
                invalid += 1
        return HandlerResult(
            text="\n".join(lines),
            metadata={
                "handler": "jsonl",
                "n_records": valid,
                "n_invalid": invalid,
            },
        )


class _YamlHandler:
    """YAML reader (PyYAML is in core deps)."""

    def parse(self, file_path: str) -> HandlerResult:
        import yaml

        raw = _read_text_smart(Path(file_path))
        try:
            obj = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            return HandlerResult(
                text=raw,
                metadata={"handler": "yaml", "parse_error": str(e), "fallback": True},
            )
        text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
        return HandlerResult(
            text=text,
            metadata={"handler": "yaml", "top_level_type": type(obj).__name__},
        )


class _TomlHandler:
    """TOML reader (Python 3.11+ stdlib)."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            import tomllib  # 3.11+
        except ImportError:  # pragma: no cover - older Pythons
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                return HandlerResult(
                    text=_read_text_smart(Path(file_path)),
                    metadata={"handler": "toml", "fallback": True},
                )
        path = Path(file_path)
        try:
            obj = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            return HandlerResult(
                text=_read_text_smart(path),
                metadata={"handler": "toml", "parse_error": str(e), "fallback": True},
            )
        return HandlerResult(
            text=_json.dumps(obj, indent=2, ensure_ascii=False),
            metadata={"handler": "toml"},
        )


class _XmlHandler:
    """XML reader -- best-effort text extraction via stdlib ``xml.etree``."""

    def parse(self, file_path: str) -> HandlerResult:
        path = Path(file_path)
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
        except ET.ParseError:
            return HandlerResult(
                text=_read_text_smart(path),
                metadata={"handler": "xml", "fallback": True},
            )

        def _walk(elem) -> list[str]:
            parts: list[str] = []
            if elem.text and elem.text.strip():
                parts.append(elem.text.strip())
            for child in elem:
                parts.extend(_walk(child))
                if child.tail and child.tail.strip():
                    parts.append(child.tail.strip())
            return parts

        text = "\n".join(_walk(root))
        return HandlerResult(
            text=text,
            metadata={"handler": "xml", "root_tag": root.tag},
        )


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
class _StdlibHtmlStripper(_StdLibHTMLParser):
    """Stdlib fallback when BeautifulSoup isn't installed."""

    SKIP_TAGS = {"script", "style", "noscript"}

    def __init__(self):
        super().__init__()
        self._buf: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, _attrs):
        if tag.lower() in self.SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag.lower() in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._buf.append(data)

    def get_text(self) -> str:
        text = " ".join(self._buf)
        return re.sub(r"\s+", " ", text).strip()


class _HtmlHandler:
    """HTML reader with BeautifulSoup (preferred) + stdlib fallback."""

    def parse(self, file_path: str) -> HandlerResult:
        raw = _read_text_smart(Path(file_path))
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()
            title = soup.title.string.strip() if soup.title and soup.title.string else None
            meta: dict[str, Any] = {"handler": "html", "engine": "beautifulsoup"}
            if title:
                meta["title"] = title
            return HandlerResult(text=text, metadata=meta)
        except ImportError:
            pass

        # Stdlib fallback
        stripper = _StdlibHtmlStripper()
        try:
            stripper.feed(raw)
        except Exception:
            return HandlerResult(text=raw, metadata={"handler": "html", "fallback": True})
        return HandlerResult(
            text=stripper.get_text(),
            metadata={"handler": "html", "engine": "stdlib"},
        )


# ---------------------------------------------------------------------------
# Office formats (lazy-imported; helpful errors if extras missing)
# ---------------------------------------------------------------------------
class _PdfHandler:
    """PDF reader via PyMuPDF -- requires ``lake4rag[pdf]`` or ``[universal]``."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ImportError(
                "Parsing .pdf requires PyMuPDF. "
                "Install with: pip install 'lake4rag[pdf]' "
                "(or 'lake4rag[universal]' for the full bundle)."
            ) from e

        pages: list[str] = []
        with fitz.open(file_path) as doc:
            page_count = doc.page_count
            for page in doc:
                txt = page.get_text("text") or ""
                if txt.strip():
                    pages.append(txt)
        return HandlerResult(
            text="\n\n".join(pages),
            metadata={
                "handler": "pdf",
                "page_count": page_count,
                "kept_pages": len(pages),
            },
        )


class _DocxHandler:
    """``.docx`` via ``docx2txt`` (pure-Python, ~0.1 MB)."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            import docx2txt
        except ImportError as e:
            raise ImportError(
                "Parsing .docx requires docx2txt. "
                "Install with: pip install 'lake4rag[universal]' or pip install docx2txt"
            ) from e
        text = docx2txt.process(file_path) or ""
        return HandlerResult(
            text=text.strip(),
            metadata={"handler": "docx", "engine": "docx2txt"},
        )


class _PptxHandler:
    """``.pptx`` via ``python-pptx``."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            from pptx import Presentation
        except ImportError as e:
            raise ImportError(
                "Parsing .pptx requires python-pptx. "
                "Install with: pip install 'lake4rag[universal]' or pip install python-pptx"
            ) from e

        prs = Presentation(file_path)
        slides_text: list[str] = []
        for i, slide in enumerate(prs.slides, start=1):
            buf: list[str] = [f"--- Slide {i} ---"]
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    buf.append(shape.text)
            slides_text.append("\n".join(buf))
        return HandlerResult(
            text="\n\n".join(slides_text),
            metadata={"handler": "pptx", "slide_count": len(prs.slides)},
        )


class _XlsxHandler:
    """``.xlsx`` via ``openpyxl`` -- one section per worksheet."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            from openpyxl import load_workbook
        except ImportError as e:
            raise ImportError(
                "Parsing .xlsx requires openpyxl. "
                "Install with: pip install 'lake4rag[universal]' or pip install openpyxl"
            ) from e

        wb = load_workbook(file_path, data_only=True, read_only=True)
        sheets: list[str] = []
        sheet_names: list[str] = []
        for name in wb.sheetnames:
            sheet_names.append(name)
            ws = wb[name]
            rows: list[str] = [f"--- Sheet: {name} ---"]
            for row in ws.iter_rows(values_only=True):
                if any(c is not None for c in row):
                    rows.append("\t".join("" if c is None else str(c) for c in row))
            sheets.append("\n".join(rows))
        wb.close()
        return HandlerResult(
            text="\n\n".join(sheets),
            metadata={
                "handler": "xlsx",
                "n_sheets": len(sheet_names),
                "sheets": sheet_names,
            },
        )


class _EpubHandler:
    """``.epub`` via ``ebooklib``."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            from ebooklib import ITEM_DOCUMENT, epub
        except ImportError as e:
            raise ImportError(
                "Parsing .epub requires ebooklib + beautifulsoup4. "
                "Install with: pip install 'lake4rag[universal]' or pip install ebooklib beautifulsoup4"
            ) from e

        book = epub.read_epub(file_path)
        chunks: list[str] = []
        for item in book.get_items_of_type(ITEM_DOCUMENT):
            html_bytes = item.get_content()
            try:
                from bs4 import BeautifulSoup

                soup = BeautifulSoup(html_bytes, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
            except ImportError:
                stripper = _StdlibHtmlStripper()
                stripper.feed(html_bytes.decode("utf-8", errors="replace"))
                text = stripper.get_text()
            if text:
                chunks.append(text)
        title = book.get_metadata("DC", "title")
        return HandlerResult(
            text="\n\n".join(chunks),
            metadata={
                "handler": "epub",
                "title": title[0][0] if title else None,
                "n_documents": len(chunks),
            },
        )


class _RtfHandler:
    """``.rtf`` via ``striprtf``."""

    def parse(self, file_path: str) -> HandlerResult:
        try:
            from striprtf.striprtf import rtf_to_text
        except ImportError as e:
            raise ImportError(
                "Parsing .rtf requires striprtf. "
                "Install with: pip install 'lake4rag[universal]' or pip install striprtf"
            ) from e
        raw = _read_text_smart(Path(file_path))
        return HandlerResult(
            text=rtf_to_text(raw),
            metadata={"handler": "rtf"},
        )


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------
class _FallbackHandler:
    """Best-effort UTF-8 decode for unknown file types."""

    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding

    def parse(self, file_path: str) -> HandlerResult:
        path = Path(file_path)
        return HandlerResult(
            text=_read_text_smart(path, self.encoding),
            metadata={"handler": "fallback", "fallback": True},
        )


__all__ = ["ExtensionHandler", "HandlerResult", "UniversalParser"]
