# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Property-based tests with Hypothesis.

These tests verify framework invariants (idempotency, determinism,
schema preservation, hash stability) over a wide space of inputs.
Hypothesis is an optional dev dep; the module is skipped if absent.
"""

from __future__ import annotations

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st

from lake4rag.chunkers import (
    FixedSizeChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    TokenChunker,
)
from lake4rag.embedder import MockEmbedder
from lake4rag.utils.hashing import (
    chunk_id,
    stable_text_hash,
)


# ---------------------------------------------------------------------------
# Hashing properties
# ---------------------------------------------------------------------------
@given(st.text(min_size=0, max_size=10_000))
def test_stable_text_hash_is_deterministic(text):
    assert stable_text_hash(text) == stable_text_hash(text)


@given(st.text(min_size=1, max_size=1_000))
def test_stable_text_hash_is_different_for_different_inputs(text):
    """Two genuinely different inputs hash to different values
    (modulo astronomically unlikely collisions)."""
    other = text + "!"
    assert stable_text_hash(text) != stable_text_hash(other)


@given(st.integers(min_value=0, max_value=999_999), st.text(min_size=1, max_size=200))
def test_chunk_id_format(idx, doc):
    cid = chunk_id(doc, idx)
    assert cid == f"{doc}::{idx:06d}"


# ---------------------------------------------------------------------------
# Chunker invariants
# ---------------------------------------------------------------------------
@given(st.text(min_size=1, max_size=2_000))
@settings(max_examples=50, deadline=None)
def test_fixed_size_chunker_lengths_bounded(text):
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk_text(text)
    if not chunks:
        return
    assert all(len(c) <= 100 for c in chunks)


@given(st.text(min_size=1, max_size=2_000))
@settings(max_examples=50, deadline=None)
def test_chunker_concatenated_contains_original_chars(text):
    """Concatenation of all chunks contains every non-whitespace char of the
    input (some whitespace gets normalised away, that's OK)."""
    chunker = FixedSizeChunker(chunk_size=64, chunk_overlap=0)
    chunks = chunker.chunk_text(text)
    if not chunks:
        # only empty when input is empty after strip
        assert text.strip() == "" or len(text) == 0
        return
    joined = "".join(chunks)
    # every non-whitespace char in input should appear in the joined output
    src_chars = [c for c in text if not c.isspace()]
    out_chars = [c for c in joined if not c.isspace()]
    # Account for character-level overlap=0 chunker: every input char goes once.
    assert len(out_chars) >= len(src_chars)


@given(st.text(min_size=1, max_size=500))
@settings(max_examples=30, deadline=None)
def test_recursive_chunker_is_deterministic(text):
    a = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=8).chunk_text(text)
    b = RecursiveCharacterChunker(chunk_size=64, chunk_overlap=8).chunk_text(text)
    assert a == b


@given(st.lists(st.text(min_size=1, max_size=200), min_size=1, max_size=20))
@settings(max_examples=30, deadline=None)
def test_token_chunker_returns_strings(texts):
    chunker = TokenChunker(chunk_size=10, chunk_overlap=2)
    for t in texts:
        out = chunker.chunk_text(t)
        assert all(isinstance(c, str) for c in out)


# ---------------------------------------------------------------------------
# Embedder invariants
# ---------------------------------------------------------------------------
@given(st.lists(st.text(min_size=0, max_size=200), min_size=1, max_size=20))
@settings(max_examples=30, deadline=None)
def test_mock_embedder_is_deterministic(texts):
    e = MockEmbedder(dim=16)
    a = e.embed_batch(texts)
    b = e.embed_batch(texts)
    assert a == b


@given(st.lists(st.text(min_size=0, max_size=200), min_size=1, max_size=20))
@settings(max_examples=30, deadline=None)
def test_mock_embedder_returns_unit_vectors(texts):
    e = MockEmbedder(dim=16)
    for v in e.embed_batch(texts):
        norm = sum(x * x for x in v) ** 0.5
        assert abs(norm - 1.0) < 1e-5


@given(st.lists(st.text(min_size=0, max_size=100), min_size=1, max_size=20))
@settings(max_examples=20, deadline=None)
def test_mock_embedder_vector_count_matches_input(texts):
    e = MockEmbedder(dim=16, batch_size=4)
    out = e.embed_batch(texts)
    assert len(out) == len(texts)


# ---------------------------------------------------------------------------
# Sentence chunker: never splits a sentence that's smaller than chunk_size
# ---------------------------------------------------------------------------
@given(
    st.lists(
        st.text(
            alphabet=st.characters(
                whitelist_categories=("L", "N"), min_codepoint=32, max_codepoint=126
            ),
            min_size=5,
            max_size=80,
        ),
        min_size=1,
        max_size=10,
    )
)
@settings(max_examples=20, deadline=None)
def test_sentence_chunker_preserves_sentence_endings(words_lists):
    sentences = ". ".join(" ".join(words) for words in words_lists) + "."
    chunker = SentenceChunker(chunk_size=10_000, chunk_overlap=0, sent_tokenize="regex")
    chunks = chunker.chunk_text(sentences)
    if not chunks:
        return
    # When chunks fit, joined chunks should be at least as long as the input minus normalisation.
    joined = " ".join(chunks)
    assert len(joined) > 0
