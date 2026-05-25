# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Run the conformance mixin suites against every built-in implementation.

If a single conformance test fails, *every* implementation is suspect
because the contract is violated. Treat failures here as P0.
"""

from __future__ import annotations

from lake4rag.chunkers import (
    FixedSizeChunker,
    MarkdownHeaderChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    TokenChunker,
)
from lake4rag.embedder import MockEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.sinks import InMemorySink
from lake4rag.testing import (
    BaseChunkerConformance,
    BaseEmbedderConformance,
    BaseParserConformance,
    BaseSinkConformance,
)


# ---------------------------------------------------------------------------
# Parser conformance
# ---------------------------------------------------------------------------
class TestSimpleTextParserConformance(BaseParserConformance):
    @classmethod
    def make_parser(cls):
        return SimpleTextParser()


# ---------------------------------------------------------------------------
# Chunker conformance -- one class per built-in
# ---------------------------------------------------------------------------
class TestFixedSizeConformance(BaseChunkerConformance):
    @classmethod
    def make_chunker(cls):
        return FixedSizeChunker(chunk_size=64, chunk_overlap=8)


class TestRecursiveConformance(BaseChunkerConformance):
    @classmethod
    def make_chunker(cls):
        return RecursiveCharacterChunker(chunk_size=64, chunk_overlap=8)


class TestTokenConformance(BaseChunkerConformance):
    @classmethod
    def make_chunker(cls):
        return TokenChunker(chunk_size=20, chunk_overlap=2)


class TestSentenceConformance(BaseChunkerConformance):
    @classmethod
    def make_chunker(cls):
        return SentenceChunker(chunk_size=80, chunk_overlap=0)


class TestMarkdownHeaderConformance(BaseChunkerConformance):
    @classmethod
    def make_chunker(cls):
        return MarkdownHeaderChunker(max_depth=3)


# ---------------------------------------------------------------------------
# Embedder conformance
# ---------------------------------------------------------------------------
class TestMockEmbedderConformance(BaseEmbedderConformance):
    @classmethod
    def make_embedder(cls):
        return MockEmbedder(dim=16)


# ---------------------------------------------------------------------------
# Sink conformance
# ---------------------------------------------------------------------------
class TestInMemorySinkConformance(BaseSinkConformance):
    @classmethod
    def make_sink(cls):
        return InMemorySink()


class TestNativeLakeSinkBruteForceConformance(BaseSinkConformance):
    @classmethod
    def make_sink(cls):
        from lake4rag.sinks import NativeLakeSink

        return NativeLakeSink(engine="brute_force")
