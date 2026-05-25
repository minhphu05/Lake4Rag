# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Tests for the LangChain-inspired features.

Each section validates one cross-pollinated capability:

1. ``Language`` enum + ``RecursiveCharacterChunker.from_language(...)``
2. ``HTMLHeaderChunker``
3. ``EmbeddingCache`` (cache wrapper)
4. ``NativeLakeSink.search_mmr(...)`` (Maximal Marginal Relevance)
5. ``NativeLakeSink.search_with_parent_doc(...)``
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from lake4rag import HTMLHeaderChunker, Language, RecursiveCharacterChunker
from lake4rag.chunkers import get_separators_for_language
from lake4rag.embedder import EmbeddingCache, MockEmbedder
from lake4rag.sinks import InMemorySink, NativeLakeSink
from lake4rag.utils.schemas import GOLD_SCHEMA, SILVER_SCHEMA


# =============================================================================
# 1. Language enum + from_language() factory
# =============================================================================
class TestLanguageEnum:
    def test_python_separators(self):
        seps = get_separators_for_language(Language.PYTHON)
        assert "\nclass " in seps
        assert "\ndef " in seps
        assert seps[-1] == ""  # character fallback

    def test_go_separators(self):
        seps = get_separators_for_language(Language.GO)
        assert "\nfunc " in seps
        assert "\ntype " in seps

    def test_html_separators(self):
        seps = get_separators_for_language(Language.HTML)
        assert any(s.startswith("<body") for s in seps)
        assert any(s.startswith("<h1") for s in seps)

    def test_sql_separators(self):
        seps = get_separators_for_language(Language.SQL)
        assert "\nSELECT " in seps
        assert "\nWHERE " in seps

    def test_unknown_language_raises(self):
        # Build a fake string-like that isn't in the registry.
        class _Fake:
            value = "fake"

            def __repr__(self):
                return "Language.FAKE"

        with pytest.raises(ValueError, match="No predefined separators"):
            get_separators_for_language(_Fake())  # type: ignore[arg-type]


class TestRecursiveCharacterChunkerFromLanguage:
    def test_python_chunker_uses_class_def_boundaries(self):
        chunker = RecursiveCharacterChunker.from_language(
            Language.PYTHON, chunk_size=200, chunk_overlap=0
        )
        code = (
            "import os\n\n"
            "class Foo:\n    def bar(self):\n        return 1\n\n"
            "class Baz:\n    def qux(self):\n        return 2\n"
        )
        chunks = chunker.chunk_text(code)
        # Both classes should land in the result; one or the other may
        # share a chunk depending on size, but the boundaries are taken.
        joined = "\n".join(chunks)
        assert "class Foo" in joined
        assert "class Baz" in joined

    def test_go_chunker(self):
        chunker = RecursiveCharacterChunker.from_language(
            Language.GO, chunk_size=200, chunk_overlap=0
        )
        code = (
            "package main\n\n"
            "func add(a, b int) int { return a + b }\n\n"
            "func sub(a, b int) int { return a - b }\n"
        )
        chunks = chunker.chunk_text(code)
        joined = "\n".join(chunks)
        assert "func add" in joined
        assert "func sub" in joined

    def test_from_language_rejects_non_enum(self):
        with pytest.raises(TypeError, match="Language enum"):
            RecursiveCharacterChunker.from_language("python")  # type: ignore[arg-type]


# =============================================================================
# 2. HTMLHeaderChunker
# =============================================================================
SAMPLE_HTML = """
<html>
  <body>
    <h1>Page Title</h1>
    <p>Intro paragraph.</p>
    <h2>Section A</h2>
    <p>Body of A.</p>
    <h3>Subsection A.1</h3>
    <p>Detail under A.1.</p>
    <h2>Section B</h2>
    <p>Body of B.</p>
  </body>
</html>
"""


class TestHTMLHeaderChunker:
    def test_splits_at_h1_h2_h3(self):
        chunker = HTMLHeaderChunker(max_depth=3)
        chunks = chunker.chunk_text(SAMPLE_HTML)
        # Each <h1>/<h2>/<h3> -> a chunk; intro paragraph attaches to no
        # header so it lives with its preceding context.
        joined = " | ".join(chunks)
        assert "Page Title" in joined
        assert "Section A" in joined
        assert "Subsection A.1" in joined
        assert "Section B" in joined

    def test_max_depth_caps_split(self):
        # max_depth=2 means h3 isn't a boundary -> Subsection A.1 merges
        # into Section A.
        c2 = HTMLHeaderChunker(max_depth=2).chunk_text(SAMPLE_HTML)
        c3 = HTMLHeaderChunker(max_depth=3).chunk_text(SAMPLE_HTML)
        assert len(c2) <= len(c3)

    def test_invalid_max_depth(self):
        with pytest.raises(ValueError):
            HTMLHeaderChunker(max_depth=0)
        with pytest.raises(ValueError):
            HTMLHeaderChunker(max_depth=10)

    def test_chunk_dataframe_attaches_header_path(self):
        from lake4rag.utils.schemas import BRONZE_SCHEMA

        chunker = HTMLHeaderChunker(max_depth=3)
        df = pl.DataFrame(
            {
                "doc_id": ["d-1"],
                "source_uri": ["mem://1"],
                "raw_text": [SAMPLE_HTML],
                "content_hash": ["h" * 64],
                "ingested_at": [datetime.now(tz=timezone.utc)],
                "parser_name": ["html"],
                "metadata": ["{}"],
            },
            schema=BRONZE_SCHEMA,
        )
        out = chunker.chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
        assert set(out.columns) == set(SILVER_SCHEMA)
        # Every chunk's metadata has a header_path field.
        for m in out["metadata"].to_list():
            meta = json.loads(m)
            assert "header_path" in meta

    def test_html_with_no_headers_yields_text(self):
        chunker = HTMLHeaderChunker(max_depth=3)
        chunks = chunker.chunk_text("<p>just a paragraph</p>")
        assert any("just a paragraph" in c for c in chunks)


# =============================================================================
# 3. EmbeddingCache
# =============================================================================
class TestEmbeddingCache:
    def test_hits_after_first_call(self):
        e = MockEmbedder(dim=8)
        cached = EmbeddingCache(e)
        out1 = cached.embed_batch(["alpha", "beta"])
        assert cached.cache_stats.misses == 2
        assert cached.cache_stats.hits == 0

        out2 = cached.embed_batch(["alpha", "beta"])
        # Now full hits.
        assert cached.cache_stats.hits == 2
        assert out1 == out2

    def test_partial_hits(self):
        cached = EmbeddingCache(MockEmbedder(dim=8))
        cached.embed_batch(["a", "b"])  # 2 misses
        cached.embed_batch(["a", "c"])  # 1 hit (a), 1 miss (c)
        assert cached.cache_stats.hits == 1
        assert cached.cache_stats.misses == 3

    def test_persistent_cache_round_trip(self, tmp_path: Path):
        cache_file = tmp_path / "cache.jsonl"

        e1 = EmbeddingCache(MockEmbedder(dim=8), cache_path=cache_file, flush_every=1)
        e1.embed_batch(["alpha", "beta"])
        assert cache_file.exists()

        # New instance, new MockEmbedder -- but cached entries are reused.
        e2 = EmbeddingCache(MockEmbedder(dim=8), cache_path=cache_file)
        out = e2.embed_batch(["alpha", "beta"])
        assert e2.cache_stats.hits == 2
        assert e2.cache_stats.misses == 0
        # Values match what e1 computed.
        assert out == e1.embed_batch(["alpha", "beta"])  # all hits

    def test_clear_resets_state(self):
        e = EmbeddingCache(MockEmbedder(dim=8))
        e.embed_batch(["x"])
        assert len(e) == 1
        e.clear()
        assert len(e) == 0
        assert e.cache_stats.hits == 0

    def test_eviction_respects_max_in_memory(self):
        e = EmbeddingCache(MockEmbedder(dim=8), max_in_memory=3)
        for s in ["a", "b", "c", "d", "e"]:
            e.embed_batch([s])
        # FIFO eviction kicks in -- size capped.
        assert len(e) == 3

    def test_only_accepts_baseembedder(self):
        with pytest.raises(TypeError, match="BaseEmbedder"):
            EmbeddingCache("not-an-embedder")  # type: ignore[arg-type]

    def test_cache_keyed_by_model(self):
        # Two different models with identical text -> distinct cache entries.
        e_a = MockEmbedder(dim=8, model="model-a")
        e_b = MockEmbedder(dim=8, model="model-b")
        cache_a = EmbeddingCache(e_a)
        cache_b = EmbeddingCache(e_b)
        cache_a.embed_batch(["same text"])
        cache_b.embed_batch(["same text"])
        assert cache_a.cache_stats.hits == 0
        assert cache_b.cache_stats.hits == 0  # separate cache keyspaces

    def test_async_path(self):
        import asyncio

        e = EmbeddingCache(MockEmbedder(dim=8))
        out_sync = e.embed_batch(["a", "b"])
        # Async path now sees full hits.
        out_async = asyncio.run(e.embed_batch_async(["a", "b"]))
        assert out_sync == out_async
        assert e.cache_stats.hits == 2


# =============================================================================
# 4. NativeLakeSink.search_mmr
# =============================================================================
def _gold_row(chunk_id: str, vector: list[float], **extra) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": extra.get("doc_id", "d"),
        "text": extra.get("text", f"text-{chunk_id}"),
        "vector": vector,
        "vector_dim": len(vector),
        "model": "test",
        "content_hash": f"h-{chunk_id}",
        "embedded_at": datetime.now(tz=timezone.utc),
        "metadata": "{}",
    }


def _gold_df(rows):
    return pl.DataFrame(rows, schema=GOLD_SCHEMA)


class TestSearchMMR:
    def test_lambda_1_equals_plain_search(self):
        """lambda_mult=1.0 means pure relevance -> should match search()."""
        sink = NativeLakeSink(engine="brute_force")
        sink.ensure_schema(dim=4)
        rows = [
            _gold_row("a", [1.0, 0.0, 0.0, 0.0]),
            _gold_row("b", [0.99, 0.01, 0.0, 0.0]),
            _gold_row("c", [0.98, 0.02, 0.0, 0.0]),
            _gold_row("d", [0.0, 1.0, 0.0, 0.0]),
        ]
        sink.upsert(_gold_df(rows))
        plain = sink.search([1.0, 0.0, 0.0, 0.0], k=3)
        mmr = sink.search_mmr([1.0, 0.0, 0.0, 0.0], k=3, fetch_k=4, lambda_mult=1.0)
        # First hit identical (the closest match).
        assert plain["chunk_id"][0] == mmr["chunk_id"][0]

    def test_lambda_0_diversifies(self):
        """lambda_mult=0.0 means pure diversity -> spread across the
        candidate space."""
        sink = NativeLakeSink(engine="brute_force")
        sink.ensure_schema(dim=4)
        rows = [
            _gold_row("near1", [1.0, 0.0, 0.0, 0.0]),
            _gold_row("near2", [0.99, 0.01, 0.0, 0.0]),
            _gold_row("near3", [0.98, 0.02, 0.0, 0.0]),
            _gold_row("far", [0.0, 0.0, 0.0, 1.0]),
        ]
        sink.upsert(_gold_df(rows))
        diversified = sink.search_mmr([1.0, 0.0, 0.0, 0.0], k=2, fetch_k=4, lambda_mult=0.0)
        # With diversity-only, pick near1 first then jump to "far".
        ids = diversified["chunk_id"].to_list()
        assert "near1" in ids
        assert "far" in ids

    def test_invalid_lambda_raises(self):
        sink = NativeLakeSink(engine="brute_force")
        with pytest.raises(ValueError, match="lambda_mult"):
            sink.search_mmr([0.0] * 4, k=1, lambda_mult=1.5)

    def test_filter_works_with_mmr(self):
        sink = NativeLakeSink(engine="brute_force")
        sink.ensure_schema(dim=4)
        rows = [
            _gold_row("a", [1.0, 0.0, 0.0, 0.0], doc_id="d1"),
            _gold_row("b", [0.5, 0.5, 0.0, 0.0], doc_id="d2"),
            _gold_row("c", [0.0, 1.0, 0.0, 0.0], doc_id="d1"),
        ]
        sink.upsert(_gold_df(rows))
        out = sink.search_mmr(
            [1.0, 0.0, 0.0, 0.0],
            k=2,
            fetch_k=10,
            lambda_mult=0.5,
            filter={"doc_id": "d1"},
        )
        assert all(r["doc_id"] == "d1" for r in out.iter_rows(named=True))


# =============================================================================
# 5. NativeLakeSink.search_with_parent_doc
# =============================================================================
class TestParentDocRetrieval:
    def test_dedupes_by_doc_id(self):
        sink = NativeLakeSink(engine="brute_force")
        sink.ensure_schema(dim=4)
        rows = [
            _gold_row("a1", [1.0, 0.0, 0.0, 0.0], doc_id="doc-1"),
            _gold_row("a2", [0.99, 0.01, 0.0, 0.0], doc_id="doc-1"),
            _gold_row("b1", [0.0, 1.0, 0.0, 0.0], doc_id="doc-2"),
        ]
        sink.upsert(_gold_df(rows))
        out = sink.search_with_parent_doc([1.0, 0.0, 0.0, 0.0], k=5, unique=True)
        doc_ids = out["doc_id"].to_list()
        assert len(doc_ids) == len(set(doc_ids))  # all unique

    def test_can_disable_dedup(self):
        sink = NativeLakeSink(engine="brute_force")
        sink.ensure_schema(dim=4)
        rows = [
            _gold_row("a1", [1.0, 0.0, 0.0, 0.0], doc_id="doc-1"),
            _gold_row("a2", [0.99, 0.01, 0.0, 0.0], doc_id="doc-1"),
        ]
        sink.upsert(_gold_df(rows))
        out = sink.search_with_parent_doc([1.0, 0.0, 0.0, 0.0], k=5, unique=False)
        doc_ids = out["doc_id"].to_list()
        # Both chunks of the same doc returned.
        assert doc_ids.count("doc-1") == 2

    def test_empty_corpus(self):
        sink = NativeLakeSink(engine="brute_force")
        out = sink.search_with_parent_doc([0.0] * 4, k=5)
        assert out.is_empty()


# =============================================================================
# Bonus: comprehensive cache + langchain feature combo
# =============================================================================
class TestCachedEmbedderInPipeline:
    def test_cache_works_inside_pipeline(self, tmp_path: Path):
        from lake4rag import RAGPipeline
        from lake4rag.parsers import SimpleTextParser
        from lake4rag.processors import PolarsProcessor

        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "a.txt").write_text("alpha alpha alpha\n" * 5, encoding="utf-8")
        (notes / "b.txt").write_text("beta beta beta\n" * 5, encoding="utf-8")

        cached = EmbeddingCache(MockEmbedder(dim=16))

        pipe = (
            RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
            .with_parser(SimpleTextParser())
            .with_processor(PolarsProcessor(chunk_size=64, chunk_overlap=0))
            .with_embedder(cached)
            .with_sink(InMemorySink())
        )
        pipe.run_incremental_sync(source=str(notes))
        assert cached.cache_stats.misses > 0

        # Re-running on the same files should be a no-op (Gold already has
        # all chunks). The cache won't even be touched in that path -- the
        # framework's content-hash dedup short-circuits before reaching us.
        first_hits = cached.cache_stats.hits
        pipe.run_incremental_sync(source=str(notes))
        assert cached.cache_stats.hits == first_hits  # didn't increase
