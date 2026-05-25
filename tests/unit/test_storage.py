# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""DeltaLakeStorage tests against a local file:// store."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag.storage import DeltaLakeStorage, StorageLayer
from lake4rag.utils.schemas import BRONZE_SCHEMA


def _bronze_row(doc_id: str, content_hash: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "doc_id": [doc_id],
            "source_uri": [f"file:///{doc_id}"],
            "raw_text": [f"text-{doc_id}"],
            "content_hash": [content_hash],
            "ingested_at": [datetime.now(tz=timezone.utc)],
            "parser_name": ["test"],
            "metadata": ["{}"],
        },
        schema=BRONZE_SCHEMA,
    )


def test_exists_false_on_empty_dir(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    assert not s.exists(StorageLayer.BRONZE)


def test_read_empty_returns_typed_empty(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    df = s.read(StorageLayer.BRONZE)
    assert df.is_empty()
    assert "doc_id" in df.columns


def test_merge_then_read(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    s.merge(StorageLayer.BRONZE, _bronze_row("a", "h1"), key="doc_id")
    df = s.read(StorageLayer.BRONZE)
    assert df.height == 1
    assert df["doc_id"][0] == "a"


def test_merge_upserts_same_key(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    s.merge(StorageLayer.BRONZE, _bronze_row("a", "h1"), key="doc_id")
    s.merge(StorageLayer.BRONZE, _bronze_row("a", "h2"), key="doc_id")
    df = s.read(StorageLayer.BRONZE)
    assert df.height == 1
    assert df["content_hash"][0] == "h2"


def test_versioning(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    assert s.current_version(StorageLayer.BRONZE) == -1
    s.merge(StorageLayer.BRONZE, _bronze_row("a", "h1"), key="doc_id")
    v1 = s.current_version(StorageLayer.BRONZE)
    s.merge(StorageLayer.BRONZE, _bronze_row("b", "h2"), key="doc_id")
    v2 = s.current_version(StorageLayer.BRONZE)
    assert v2 > v1


def test_checkpoint_roundtrip(tmp_path: Path):
    s = DeltaLakeStorage(f"file://{tmp_path.as_posix()}")
    assert s.read_checkpoint("sink-x") == -1
    s.write_checkpoint("sink-x", 7)
    assert s.read_checkpoint("sink-x") == 7
