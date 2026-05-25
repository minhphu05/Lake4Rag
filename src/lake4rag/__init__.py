# Copyright 2026 Lake4Rag Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Lake4Rag: a high-performance, stateful RAG data pipeline framework.

Lake4Rag is a *compute engine* for the Retrieval-Augmented Generation
(RAG) life-cycle. It treats your corpus as a versioned data product
sitting on a lakehouse (Bronze / Silver / Gold tables backed by Delta
Lake) and synchronises only what changed into your favourite vector
database.

The public surface re-exported here is intentionally small. Anything
deeper lives in the submodules and can be imported lazily.

Example:
    >>> from lake4rag import RAGPipeline, PolarsProcessor
    >>> from lake4rag.embedder import MockEmbedder
    >>> from lake4rag.sinks import InMemorySink
    >>> pipeline = (
    ...     RAGPipeline(storage_uri="file:///tmp/lake4rag-demo")
    ...     .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=32))
    ...     .with_embedder(MockEmbedder(dim=64))
    ...     .with_sink(InMemorySink())
    ... )
    >>> pipeline.run_incremental_sync(source="./my_notes/")
"""

from __future__ import annotations

from lake4rag._version import __version__
from lake4rag.chunkers import (
    BaseChunker,
    FixedSizeChunker,
    HTMLHeaderChunker,
    Language,
    MarkdownHeaderChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    TokenChunker,
)
from lake4rag.config import PipelineConfig
from lake4rag.parsers import UniversalParser
from lake4rag.pipeline import RAGPipeline, SyncReport
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink, NativeLakeSink
from lake4rag.storage import DeltaLakeStorage

__all__ = [
    "BaseChunker",
    "DeltaLakeStorage",
    "FixedSizeChunker",
    "HTMLHeaderChunker",
    "InMemorySink",
    "Language",
    "MarkdownHeaderChunker",
    "NativeLakeSink",
    "PipelineConfig",
    "PolarsProcessor",
    "RAGPipeline",
    "RecursiveCharacterChunker",
    "SentenceChunker",
    "SyncReport",
    "TokenChunker",
    "UniversalParser",
    "__version__",
]
