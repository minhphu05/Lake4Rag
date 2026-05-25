# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Chunkers: Polars-vectorized text splitters.

Lake4Rag's killer-feature chunking layer. Every chunker:

* Implements :class:`BaseChunker.chunk_dataframe` -- one Polars op,
  fully vectorized across documents.
* Adds the canonical Silver columns ``chunk_id``, ``chunk_index``,
  ``text``, ``content_hash``, ``source_doc_hash``, ``token_count``,
  ``char_count`` -- plus carries through any pre-existing columns.
* Is dependency-light: heavy tokenizers (``tiktoken``, ``tokenizers``)
  are optional extras; the chunker degrades gracefully.

Built-in chunkers:

* :class:`FixedSizeChunker`           -- pure character sliding window.
* :class:`RecursiveCharacterChunker`  -- LangChain-style hierarchical
  separators; the **default** for general prose.
* :class:`TokenChunker`               -- token-budget aware via
  ``tiktoken`` (or whitespace fallback).
* :class:`SentenceChunker`            -- pack sentences up to a
  token / character budget; supports custom sentence tokenisers
  (NLTK, blingfire, underthesea, ...).
* :class:`MarkdownHeaderChunker`      -- splits at ``#``/``##``/``###``
  headers and attaches the header path as metadata.

For a 30-second tour see :doc:`docs/modules/processor`.
"""

from __future__ import annotations

from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.fixed_size import FixedSizeChunker
from lake4rag.chunkers.html_header import HTMLHeaderChunker
from lake4rag.chunkers.language import Language, get_separators_for_language
from lake4rag.chunkers.markdown_header import MarkdownHeaderChunker
from lake4rag.chunkers.recursive import RecursiveCharacterChunker
from lake4rag.chunkers.registry import get_chunker, register_chunker
from lake4rag.chunkers.sentence import SentenceChunker
from lake4rag.chunkers.token import TokenChunker

__all__ = [
    "BaseChunker",
    "FixedSizeChunker",
    "HTMLHeaderChunker",
    "Language",
    "MarkdownHeaderChunker",
    "RecursiveCharacterChunker",
    "SentenceChunker",
    "TokenChunker",
    "get_chunker",
    "get_separators_for_language",
    "register_chunker",
]
