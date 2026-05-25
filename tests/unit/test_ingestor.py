# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""FileSystemIngestor tests."""

from __future__ import annotations

from pathlib import Path

from lake4rag.ingestor import FileSystemIngestor


def test_ingestor_discovers_text_and_md(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.md").write_text("hi", encoding="utf-8")
    (tmp_path / "c.bin").write_text("nope", encoding="utf-8")

    items = list(FileSystemIngestor().discover(str(tmp_path)))
    names = sorted(i.suggested_doc_id for i in items)
    assert names == ["a.txt", "b.md"]


def test_ingestor_recursive_default(tmp_path: Path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "deep.txt").write_text("deep", encoding="utf-8")

    items = list(FileSystemIngestor().discover(str(tmp_path)))
    assert any("deep.txt" in i.uri for i in items)


def test_ingestor_non_recursive(tmp_path: Path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "shallow.txt").write_text("a", encoding="utf-8")
    (sub / "deep.txt").write_text("b", encoding="utf-8")

    items = list(FileSystemIngestor(recursive=False).discover(str(tmp_path)))
    names = sorted(i.suggested_doc_id for i in items)
    assert names == ["shallow.txt"]


def test_ingestor_exclude_patterns(tmp_path: Path):
    (tmp_path / "keep.txt").write_text("a", encoding="utf-8")
    (tmp_path / "drop_me.txt").write_text("b", encoding="utf-8")
    items = list(FileSystemIngestor(exclude=["drop_*"]).discover(str(tmp_path)))
    names = [i.suggested_doc_id for i in items]
    assert "keep.txt" in names
    assert "drop_me.txt" not in names


def test_ingestor_missing_source_returns_empty(tmp_path: Path):
    items = list(FileSystemIngestor().discover(str(tmp_path / "does-not-exist")))
    assert items == []
