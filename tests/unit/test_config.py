# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""PipelineConfig (YAML) tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from lake4rag.config import PipelineConfig


def _yaml(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "pipeline.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_minimal_yaml_parses(tmp_path: Path):
    cfg = PipelineConfig.from_yaml(
        _yaml(
            tmp_path,
            """
storage:
  uri: file:///tmp/lake
embedder:
  type: hash
sink:
  type: inmemory
""",
        )
    )
    assert cfg.storage.uri == "file:///tmp/lake"
    assert cfg.embedder.type == "hash"
    assert cfg.sink.type == "inmemory"
    assert cfg.processor.chunk_size == 512  # default


def test_env_var_interpolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MY_DSN", "mongodb://hidden")
    cfg = PipelineConfig.from_yaml(
        _yaml(
            tmp_path,
            """
storage:
  uri: file:///tmp/lake
embedder:
  type: hash
sink:
  type: mongodb
  options:
    connection_string: ${MY_DSN}
    database: rag
    collection: c
""",
        )
    )
    assert cfg.sink.options["connection_string"] == "mongodb://hidden"


def test_unknown_top_level_field_rejected(tmp_path: Path):
    with pytest.raises(Exception):
        PipelineConfig.from_yaml(
            _yaml(
                tmp_path,
                """
storage:
  uri: file:///tmp/lake
embedder:
  type: hash
sink:
  type: inmemory
extra_unknown_field: 42
""",
            )
        )


def test_to_yaml_roundtrip(tmp_path: Path):
    cfg = PipelineConfig.from_yaml(
        _yaml(
            tmp_path,
            """
storage:
  uri: file:///tmp/lake
embedder:
  type: hash
sink:
  type: inmemory
""",
        )
    )
    rendered = cfg.to_yaml()
    assert "uri: file:///tmp/lake" in rendered
    assert "type: hash" in rendered
