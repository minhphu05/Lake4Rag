# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Parser tests."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from lake4rag.parsers import AutoParser, BaseParser, SimpleTextParser
from lake4rag.utils.schemas import PARSER_OUTPUT_SCHEMA


def test_simple_text_parser_round_trip(tmp_path: Path):
    p = tmp_path / "hello.txt"
    p.write_text("hello world", encoding="utf-8")

    df = SimpleTextParser().parse(str(p))

    assert set(df.columns) == set(PARSER_OUTPUT_SCHEMA)
    assert df["raw_text"][0] == "hello world"
    assert df["doc_id"][0].endswith("hello.txt")


def test_simple_text_parser_falls_back_on_bad_encoding(tmp_path: Path):
    p = tmp_path / "weird.txt"
    p.write_bytes(b"\xff\xfe\x00hello")  # not valid utf-8

    df = SimpleTextParser().parse(str(p))
    assert df.height == 1
    assert df["raw_text"][0] != ""


def test_simple_text_parser_strict_raises(tmp_path: Path):
    p = tmp_path / "weird.txt"
    p.write_bytes(b"\xff\xfe\x00hello")
    with pytest.raises(UnicodeDecodeError):
        SimpleTextParser(strict=True).parse(str(p))


def test_simple_text_parser_supports_extensions(tmp_path: Path):
    parser = SimpleTextParser()
    assert parser.supports("foo.txt")
    assert parser.supports("foo.md")
    assert not parser.supports("foo.pdf")


def test_auto_parser_skips_unsupported(tmp_path: Path):
    p = tmp_path / "nope.unknown"
    p.write_text("abc", encoding="utf-8")

    df = AutoParser(parsers=[SimpleTextParser()], skip_unsupported=True).parse(str(p))
    assert df.is_empty()


def test_auto_parser_dispatches_by_extension(tmp_path: Path):
    p = tmp_path / "doc.md"
    p.write_text("# title", encoding="utf-8")

    df = AutoParser(parsers=[SimpleTextParser()]).parse(str(p))
    assert df.height == 1


def test_custom_parser_via_subclass(tmp_path: Path):
    """The BYOP contract: subclass works without touching the framework."""

    class FakeParser(BaseParser):
        name = "fake"

        def parse(self, file_path: str) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "doc_id": [file_path],
                    "raw_text": ["fake content"],
                    "metadata": [self._encode_meta({"parser": self.name})],
                },
                schema=self.OUTPUT_SCHEMA,
            )

    df = FakeParser().parse("/path/to/whatever")
    assert df["raw_text"][0] == "fake content"
    assert "fake" in df["metadata"][0]
