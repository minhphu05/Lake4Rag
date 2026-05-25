# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Sinks: pluggable adapters that materialise the Gold table into a
target vector database.

The Gold Delta table is the **Source of Truth**; sinks are
*materialised views* of it. Several sinks can subscribe to the same
Gold table at the same time -- each one maintains its own checkpoint
under ``<storage_uri>/_checkpoints/sink_<name>.json``.

Built-in sinks:

* :class:`InMemorySink`          -- in-process, always available.
* :class:`PgVectorSink`          -- PostgreSQL + pgvector.
* :class:`MongoVectorSink`       -- MongoDB Atlas Vector Search.
* :class:`QdrantSink`            -- Qdrant.
* :class:`MilvusSink`            -- Milvus.
* :class:`PineconeSink`          -- Pinecone.

Optional sinks lazy-import their heavy SDKs so importing
``lake4rag.sinks`` itself stays fast and dependency-free.
"""

from __future__ import annotations

from lake4rag.sinks.base import (
    BaseSink,
    FatalSinkError,
    SinkCapabilities,
    SinkError,
    SinkStats,
    SinkWriteResult,
    TransientSinkError,
)
from lake4rag.sinks.inmemory import InMemorySink
from lake4rag.sinks.native_lake import NativeLakeSink
from lake4rag.sinks.registry import get_sink, register_sink
from lake4rag.sinks.runner import SinkRunner, chunked

__all__ = [
    "BaseSink",
    "FatalSinkError",
    "InMemorySink",
    "NativeLakeSink",
    "SinkCapabilities",
    "SinkError",
    "SinkRunner",
    "SinkStats",
    "SinkWriteResult",
    "TransientSinkError",
    "chunked",
    "get_sink",
    "register_sink",
]


def __getattr__(name: str):  # PEP 562: lazy attribute import for optional sinks
    if name == "PgVectorSink":
        from lake4rag.sinks.pgvector import PgVectorSink

        return PgVectorSink
    if name == "MongoVectorSink":
        from lake4rag.sinks.mongodb import MongoVectorSink

        return MongoVectorSink
    if name == "QdrantSink":
        from lake4rag.sinks.qdrant import QdrantSink

        return QdrantSink
    if name == "MilvusSink":
        from lake4rag.sinks.milvus import MilvusSink

        return MilvusSink
    if name == "PineconeSink":
        from lake4rag.sinks.pinecone import PineconeSink

        return PineconeSink
    raise AttributeError(f"module 'lake4rag.sinks' has no attribute {name!r}")
