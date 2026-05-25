# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Pydantic models for declarative pipeline configuration.

Two surfaces are supported:

1. **Python builder** -- ``RAGPipeline(...).with_processor(...)``.
2. **YAML / dict**     -- ``PipelineConfig.from_yaml("pipeline.yaml")``
   plus ``RAGPipeline.from_config(cfg)``.

The YAML loader expands ``${ENV_VAR}`` placeholders so secrets stay out
of source control.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    """Recursively expand ``${ENV_VAR}`` placeholders in strings."""
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Component configs
# ---------------------------------------------------------------------------
class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    uri: str = Field(..., description="Root URI for Bronze/Silver/Gold tables.")
    format: str = Field("delta", description="Open table format (currently only 'delta').")
    options: dict[str, Any] = Field(default_factory=dict)


class IngestorConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field("filesystem")
    source: str | None = Field(default=None)
    dedup_by: str = Field("content_hash")
    options: dict[str, Any] = Field(default_factory=dict)


class ParserConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field(
        "auto",
        description="One of 'auto', 'simple_text', 'fast_pdf', or a dotted path.",
    )
    options: dict[str, Any] = Field(default_factory=dict)


class ProcessorConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field("polars")
    chunk_size: int = Field(512, ge=1)
    chunk_overlap: int = Field(50, ge=0)
    strategy: str = Field("recursive", description="recursive | token | semantic")
    options: dict[str, Any] = Field(default_factory=dict)


class EmbedderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field(..., description="voyage | openai | hash | <dotted path>")
    model: str | None = Field(default=None)
    batch_size: int = Field(64, ge=1)
    max_retries: int = Field(5, ge=0)
    options: dict[str, Any] = Field(default_factory=dict)


class SinkConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = Field(..., description="pgvector | mongodb | qdrant | milvus | pinecone | inmemory")
    options: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------
class PipelineConfig(BaseModel):
    """Declarative configuration for a :class:`RAGPipeline`."""

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig
    ingestor: IngestorConfig = Field(default_factory=IngestorConfig)
    parser: ParserConfig = Field(default_factory=ParserConfig)
    processor: ProcessorConfig = Field(default_factory=ProcessorConfig)
    embedder: EmbedderConfig
    sink: SinkConfig

    # ---- Loaders ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load and validate a pipeline config from a YAML file."""
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(_expand_env(raw))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        """Load and validate from an in-memory dict (env expanded)."""
        return cls.model_validate(_expand_env(data))

    def to_yaml(self) -> str:
        """Serialise back to YAML (mostly for debugging / round-tripping)."""
        return yaml.safe_dump(
            self.model_dump(exclude_none=True),
            sort_keys=False,
            default_flow_style=False,
        )
