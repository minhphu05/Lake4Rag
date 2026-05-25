# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Tests for the small but critical hashing utilities."""

from __future__ import annotations

from lake4rag.utils.hashing import chunk_id, stable_bytes_hash, stable_text_hash


def test_stable_text_hash_is_deterministic():
    a = stable_text_hash("hello world")
    b = stable_text_hash("hello world")
    assert a == b
    assert len(a) == 64


def test_stable_text_hash_normalizes_whitespace():
    a = stable_text_hash("   hello world\n")
    b = stable_text_hash("hello world")
    assert a == b


def test_stable_text_hash_normalizes_unicode():
    composed = "caf\u00e9"  # é as single codepoint
    decomposed = "cafe\u0301"  # e + combining acute
    assert stable_text_hash(composed) == stable_text_hash(decomposed)


def test_empty_text_hash_is_empty_sentinel():
    assert stable_text_hash("") == stable_text_hash(None)  # type: ignore[arg-type]


def test_stable_bytes_hash():
    h = stable_bytes_hash(b"abc")
    assert len(h) == 64
    assert h == stable_bytes_hash(b"abc")
    assert h != stable_bytes_hash(b"abd")


def test_chunk_id_format_and_sortable():
    a = chunk_id("doc-1", 0)
    b = chunk_id("doc-1", 1)
    assert a == "doc-1::000000"
    assert b == "doc-1::000001"
    assert a < b
