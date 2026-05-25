# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""CLI tests."""

from __future__ import annotations

from pathlib import Path

import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag.cli import main


def _yaml_with_source(tmp_path: Path, source: Path) -> Path:
    body = f"""
storage:
  uri: file://{(tmp_path / "lake").as_posix()}
ingestor:
  type: filesystem
  source: {source.as_posix()}
parser:
  type: simple_text
processor:
  type: polars
  chunk_size: 128
  chunk_overlap: 16
embedder:
  type: mock
  options:
    dim: 32
sink:
  type: inmemory
"""
    p = tmp_path / "pipeline.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_cli_run_smoke(tmp_path: Path, tiny_corpus: Path, capsys: pytest.CaptureFixture[str]):
    cfg = _yaml_with_source(tmp_path, tiny_corpus)
    rc = main(["run", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SyncReport" in out


def test_cli_info(capsys: pytest.CaptureFixture[str]):
    rc = main(["info"])
    out = capsys.readouterr().out
    assert "lake4rag" in out
    assert rc == 0
