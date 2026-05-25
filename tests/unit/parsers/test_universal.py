# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""``UniversalParser`` test suite.

Per-handler tests cover every shipped extension. The test fixtures are
built on the fly from temp files so we don't carry binary blobs in git.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lake4rag.parsers import (
    BaseParser,
    ExtensionHandler,
    HandlerResult,
    UniversalParser,
)
from lake4rag.testing import assert_valid_parser
from lake4rag.utils.schemas import PARSER_OUTPUT_SCHEMA, validate_parser_output


# ---------------------------------------------------------------------------
# Helper to build sample fixtures on the fly
# ---------------------------------------------------------------------------
def _write(path: Path, content: str | bytes, *, binary: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if binary or isinstance(content, bytes):
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    else:
        path.write_text(content, encoding="utf-8")
    return path


# ===========================================================================
# Construction & API surface
# ===========================================================================
class TestApi:
    def test_default_construction_registers_many_extensions(self):
        p = UniversalParser()
        exts = p.supported_extensions()
        # Sanity: at least these are present.
        for ext in (
            ".txt",
            ".md",
            ".pdf",
            ".docx",
            ".pptx",
            ".xlsx",
            ".csv",
            ".tsv",
            ".json",
            ".jsonl",
            ".yaml",
            ".xml",
            ".html",
            ".htm",
            ".epub",
            ".rtf",
            ".py",
            ".js",
            ".sql",
        ):
            assert ext in exts

    def test_register_handler_replaces(self):
        p = UniversalParser()
        sentinel = _ConstantHandler("SENTINEL")
        p.register_handler(".txt", sentinel)
        assert p.get_handler(".txt") is sentinel

    def test_register_handler_requires_leading_dot(self):
        p = UniversalParser()
        with pytest.raises(ValueError, match="must start with"):
            p.register_handler("txt", _ConstantHandler("x"))

    def test_unregister_handler(self):
        p = UniversalParser()
        p.unregister_handler(".pdf")
        assert ".pdf" not in p.supported_extensions()

    def test_strict_unknown_raises(self, tmp_path: Path):
        p = UniversalParser(strict_unknown=True)
        path = _write(tmp_path / "x.unknown_ext", "anything")
        with pytest.raises(ValueError, match="No handler registered"):
            p.parse(str(path))

    def test_lenient_unknown_falls_back(self, tmp_path: Path):
        p = UniversalParser(strict_unknown=False)
        path = _write(tmp_path / "x.unknown_ext", "fallback content")
        df = p.parse(str(path))
        validate_parser_output(df, where="universal")
        assert df["raw_text"][0] == "fallback content"
        meta = json.loads(df["metadata"][0])
        assert meta.get("handler") == "fallback"

    def test_passes_assert_valid_parser(self, tmp_path: Path):
        # Create a tiny .txt for the conformance probe.
        f = _write(tmp_path / "h.txt", "hello universe")
        assert_valid_parser(UniversalParser(), sample_files=[str(f)])

    def test_supports_returns_true_for_lenient_mode(self):
        p = UniversalParser(strict_unknown=False)
        assert p.supports("anything.weird")

    def test_supports_filters_in_strict_mode(self):
        p = UniversalParser(strict_unknown=True)
        assert p.supports("doc.pdf")
        assert not p.supports("doc.weird")


# ===========================================================================
# Per-handler tests (text-only paths first; office formats later)
# ===========================================================================
class TestText:
    def test_txt(self, tmp_path: Path):
        f = _write(tmp_path / "a.txt", "hello txt\nworld")
        df = UniversalParser().parse(str(f))
        assert "hello txt" in df["raw_text"][0]
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "text"
        assert meta["ext"] == "txt"

    def test_md(self, tmp_path: Path):
        f = _write(tmp_path / "a.md", "# Title\n\nbody")
        df = UniversalParser().parse(str(f))
        assert "# Title" in df["raw_text"][0]


class TestCode:
    def test_python_file(self, tmp_path: Path):
        f = _write(tmp_path / "demo.py", "def foo():\n    return 1\n")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "code"
        assert meta["language"] == "python"
        assert meta["lines"] >= 2

    def test_unknown_code_extension_falls_through_to_fallback(self, tmp_path: Path):
        # .pyq isn't in the list -> falls into fallback (text passthrough)
        f = _write(tmp_path / "demo.pyq", "any text content")
        df = UniversalParser().parse(str(f))
        assert df["raw_text"][0] == "any text content"


class TestDelimited:
    def test_csv_round_trips_through_polars(self, tmp_path: Path):
        f = _write(tmp_path / "data.csv", "a,b\n1,2\n3,4\n")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "delimited"
        assert meta["n_rows"] == 2
        assert meta["n_cols"] == 2
        assert meta["columns"] == ["a", "b"]
        body = df["raw_text"][0]
        assert "a,b" in body and "1,2" in body

    def test_tsv(self, tmp_path: Path):
        f = _write(tmp_path / "data.tsv", "a\tb\n1\t2\n")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["separator"] == "\t"

    def test_csv_malformed_falls_back_to_text(self, tmp_path: Path):
        # Polars is permissive but we still want robust behaviour.
        f = _write(tmp_path / "broken.csv", "this,is,csv\nbut")  # ragged
        df = UniversalParser().parse(str(f))
        # Either path is fine; what matters is we get usable text out.
        assert df["raw_text"][0]


class TestJson:
    def test_json_object(self, tmp_path: Path):
        f = _write(tmp_path / "data.json", '{"a": 1, "b": [2, 3]}')
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "json"
        assert meta["top_level_type"] == "dict"
        assert meta["n_keys"] == 2
        # Pretty-printed body
        assert '"a": 1' in df["raw_text"][0]

    def test_json_array(self, tmp_path: Path):
        f = _write(tmp_path / "data.json", "[1, 2, 3]")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["top_level_type"] == "list"
        assert meta["n_items"] == 3

    def test_jsonl(self, tmp_path: Path):
        f = _write(
            tmp_path / "logs.jsonl",
            '{"a": 1}\n{"a": 2}\n{"a": 3}\n',
        )
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "jsonl"
        assert meta["n_records"] == 3

    def test_invalid_json_falls_back(self, tmp_path: Path):
        f = _write(tmp_path / "bad.json", "{not json}")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["fallback"] is True
        assert "parse_error" in meta


class TestYaml:
    def test_yaml(self, tmp_path: Path):
        f = _write(tmp_path / "cfg.yaml", "a: 1\nb:\n  - 2\n  - 3\n")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "yaml"
        assert meta["top_level_type"] == "dict"


class TestToml:
    def test_toml(self, tmp_path: Path):
        f = _write(
            tmp_path / "cfg.toml",
            '[section]\nkey = "value"\nnumber = 42\n',
        )
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "toml"
        assert "section" in df["raw_text"][0]


class TestXml:
    def test_xml(self, tmp_path: Path):
        f = _write(
            tmp_path / "doc.xml",
            "<root><a>hello</a><b>world</b></root>",
        )
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "xml"
        assert meta["root_tag"] == "root"
        body = df["raw_text"][0]
        assert "hello" in body
        assert "world" in body

    def test_invalid_xml_falls_back(self, tmp_path: Path):
        f = _write(tmp_path / "bad.xml", "<unclosed")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        assert meta.get("fallback") is True


class TestHtml:
    def test_html_strips_tags(self, tmp_path: Path):
        html = (
            "<html><head><title>My Page</title>"
            "<style>body{color:red}</style></head>"
            "<body><h1>Hi</h1><p>Hello <b>world</b>!</p>"
            "<script>alert(1)</script></body></html>"
        )
        f = _write(tmp_path / "p.html", html)
        df = UniversalParser().parse(str(f))
        body = df["raw_text"][0]
        # Tags removed
        assert "<h1>" not in body and "<script>" not in body
        # Contents preserved
        assert "Hi" in body and "Hello world" in body
        # Script / style content removed
        assert "alert(1)" not in body
        assert "color:red" not in body

    def test_html_engine_recorded(self, tmp_path: Path):
        f = _write(tmp_path / "p.html", "<p>hi</p>")
        df = UniversalParser().parse(str(f))
        meta = json.loads(df["metadata"][0])
        # bs4 is installed in test env; should pick beautifulsoup.
        assert meta.get("engine") in {"beautifulsoup", "stdlib"}


# ===========================================================================
# Office formats -- only run when the optional dep is installed
# ===========================================================================
class TestPdf:
    def test_pdf_parse(self, tmp_path: Path):
        pytest.importorskip("fitz")
        import fitz

        f = tmp_path / "doc.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PDF from Lake4Rag")
        doc.save(str(f))
        doc.close()

        df = UniversalParser().parse(str(f))
        assert "Hello PDF" in df["raw_text"][0]
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "pdf"
        assert meta["page_count"] == 1


class TestDocx:
    def test_docx_parse(self, tmp_path: Path):
        try:
            from docx import Document
        except ImportError:
            pytest.skip("python-docx not installed; skip DOCX construction")

        # docx2txt reads what python-docx writes -- both ship in the
        # universal extra family (python-docx is a transitive dep of
        # python-pptx).
        f = tmp_path / "doc.docx"
        doc = Document()
        doc.add_paragraph("Hello DOCX from Lake4Rag")
        doc.add_paragraph("Second paragraph")
        doc.save(str(f))

        try:
            df = UniversalParser().parse(str(f))
        except ImportError:
            pytest.skip("docx2txt not installed")
        assert "Hello DOCX" in df["raw_text"][0]
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "docx"


class TestPptx:
    def test_pptx_parse(self, tmp_path: Path):
        try:
            from pptx import Presentation
        except ImportError:
            pytest.skip("python-pptx not installed")

        f = tmp_path / "deck.pptx"
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = "My Deck"
        prs.save(str(f))

        df = UniversalParser().parse(str(f))
        assert "My Deck" in df["raw_text"][0]
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "pptx"
        assert meta["slide_count"] == 1


class TestXlsx:
    def test_xlsx_parse(self, tmp_path: Path):
        try:
            from openpyxl import Workbook
        except ImportError:
            pytest.skip("openpyxl not installed")

        f = tmp_path / "wb.xlsx"
        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        ws.append(["name", "score"])
        ws.append(["alice", 100])
        ws.append(["bob", 85])
        wb.save(str(f))

        df = UniversalParser().parse(str(f))
        body = df["raw_text"][0]
        assert "alice" in body and "100" in body
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "xlsx"
        assert meta["n_sheets"] == 1
        assert meta["sheets"] == ["Data"]


class TestEpub:
    def test_epub_parse(self, tmp_path: Path):
        try:
            from ebooklib import epub
        except ImportError:
            pytest.skip("ebooklib not installed")

        book = epub.EpubBook()
        book.set_identifier("id-123")
        book.set_title("Lake4Rag Handbook")
        book.set_language("en")
        c1 = epub.EpubHtml(title="Intro", file_name="intro.xhtml", lang="en")
        c1.content = "<html><body><h1>Intro</h1><p>Welcome to Lake4Rag.</p></body></html>"
        book.add_item(c1)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", c1]
        f = tmp_path / "book.epub"
        epub.write_epub(str(f), book)

        df = UniversalParser().parse(str(f))
        assert "Welcome to Lake4Rag" in df["raw_text"][0]
        meta = json.loads(df["metadata"][0])
        assert meta["handler"] == "epub"
        assert meta["title"] == "Lake4Rag Handbook"


class TestRtf:
    def test_rtf_parse(self, tmp_path: Path):
        try:
            import striprtf  # noqa: F401
        except ImportError:
            pytest.skip("striprtf not installed")

        f = _write(
            tmp_path / "doc.rtf",
            r"{\rtf1\ansi\deff0 Hello RTF from Lake4Rag.}",
        )
        df = UniversalParser().parse(str(f))
        assert "Hello RTF" in df["raw_text"][0]


# ===========================================================================
# BYOP integration: custom handler swap
# ===========================================================================
class _ConstantHandler:
    """Returns a fixed text body -- useful in tests."""

    def __init__(self, text: str = "STUB"):
        self._text = text

    def parse(self, file_path: str) -> HandlerResult:
        return HandlerResult(text=self._text, metadata={"handler": "stub"})


class TestCustomHandlerSwap:
    def test_user_replaces_pdf_handler(self, tmp_path: Path):
        p = UniversalParser()
        # Pretend we have an OCR-aware PDF handler the user dropped in.
        p.register_handler(".pdf", _ConstantHandler("OCR_TEXT"))
        # No actual PDF needed -- the handler ignores file content.
        f = _write(tmp_path / "scan.pdf", b"")
        df = p.parse(str(f))
        assert df["raw_text"][0] == "OCR_TEXT"

    def test_user_supplies_handlers_via_constructor(self, tmp_path: Path):
        p = UniversalParser(handlers={".weird": _ConstantHandler("custom!")})
        f = _write(tmp_path / "x.weird", "ignored")
        df = p.parse(str(f))
        assert df["raw_text"][0] == "custom!"

    def test_user_unregisters_then_falls_back(self, tmp_path: Path):
        p = UniversalParser()
        p.unregister_handler(".json")
        f = _write(tmp_path / "x.json", '{"a": 1}')
        df = p.parse(str(f))
        # No JSON handler -> fallback raw text.
        assert df["raw_text"][0] == '{"a": 1}'
        meta = json.loads(df["metadata"][0])
        assert meta.get("handler") == "fallback"

    def test_user_subclasses_universal_parser(self, tmp_path: Path):
        class MyParser(UniversalParser):
            name = "my_custom"

            def _register_defaults(self) -> None:
                # ONLY register a single extension -- intentional minimalism.
                self.register_handler(".only", _ConstantHandler("only-handler"))

        p = MyParser(strict_unknown=True)
        assert p.supported_extensions() == [".only"]
        f = _write(tmp_path / "x.only", "ignored")
        df = p.parse(str(f))
        assert df["raw_text"][0] == "only-handler"


# ===========================================================================
# Conformance: UniversalParser must satisfy the BaseParser contract.
# ===========================================================================
def test_universal_parser_is_subclass_of_base_parser():
    assert issubclass(UniversalParser, BaseParser)


def test_universal_parser_is_deterministic(tmp_path: Path):
    p = UniversalParser()
    f = _write(tmp_path / "x.md", "# Title\nbody")
    a = p.parse(str(f))
    b = p.parse(str(f))
    assert a["doc_id"][0] == b["doc_id"][0]
    assert a["raw_text"][0] == b["raw_text"][0]


def test_universal_parser_returns_canonical_schema(tmp_path: Path):
    p = UniversalParser()
    f = _write(tmp_path / "x.csv", "k,v\n1,2\n")
    df = p.parse(str(f))
    assert set(df.columns) == set(PARSER_OUTPUT_SCHEMA)


# ===========================================================================
# AutoParser default chain now includes UniversalParser as fallback
# ===========================================================================
class TestAutoParserDefaults:
    def test_auto_parser_includes_universal_fallback(self, tmp_path: Path):
        from lake4rag.parsers import AutoParser

        ap = AutoParser()
        # Should claim a totally unknown extension because UniversalParser
        # is in lenient mode by default.
        f = _write(tmp_path / "x.weird-ext", "anything")
        df = ap.parse(str(f))
        validate_parser_output(df, where="auto")

    def test_auto_parser_can_disable_universal_fallback(self, tmp_path: Path):
        from lake4rag.parsers import AutoParser

        ap = AutoParser(use_universal_fallback=False, skip_unsupported=False)
        f = _write(tmp_path / "x.unknown_x", "anything")
        with pytest.raises(ValueError):
            ap.parse(str(f))


# ===========================================================================
# ExtensionHandler protocol: any callable-like with .parse() works
# ===========================================================================
class TestProtocolCompliance:
    def test_function_style_handler(self, tmp_path: Path):
        # Even a duck-typed object satisfies the Protocol.
        class FunctionalHandler:
            def parse(self, file_path: str) -> HandlerResult:
                return HandlerResult(text=f"handled:{Path(file_path).name}")

        # type: works with the structural Protocol
        h: ExtensionHandler = FunctionalHandler()
        p = UniversalParser()
        p.register_handler(".fn", h)
        f = _write(tmp_path / "x.fn", "x")
        df = p.parse(str(f))
        assert df["raw_text"][0] == "handled:x.fn"
