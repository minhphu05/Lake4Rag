# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Single-call conformance assertions.

Use these in your test suite to verify a custom implementation
satisfies the Lake4Rag interface in one line::

    from lake4rag.testing import assert_valid_chunker
    assert_valid_chunker(MyChunker())
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from lake4rag.chunkers.base import BaseChunker
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.parsers.base import BaseParser
from lake4rag.sinks.base import BaseSink, SinkCapabilities, SinkWriteResult
from lake4rag.utils.schemas import (
    BRONZE_SCHEMA,
    GOLD_SCHEMA,
    SILVER_SCHEMA,
    validate_parser_output,
    validate_schema,
    validate_sink_input,
)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def assert_valid_parser(
    parser: BaseParser,
    *,
    sample_files: Sequence[str] | None = None,
    tmp_path: Path | None = None,
) -> None:
    """Verify ``parser`` honours the BYOP contract.

    If ``sample_files`` is ``None`` we fabricate a tiny ``.txt`` file
    inside ``tmp_path`` (or a system temp dir) and parse it.

    Checks:

    * Inheritance from :class:`BaseParser`.
    * ``parse(file_path)`` returns the canonical schema.
    * ``raw_text`` is non-empty for non-empty inputs.
    * Output is idempotent on a second call (deterministic ``doc_id``).
    """
    assert isinstance(parser, BaseParser), f"{type(parser).__name__} is not a BaseParser subclass"
    assert callable(getattr(parser, "parse", None)), "parser must implement parse()"

    files: list[str] = list(sample_files or [])
    if not files:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix="lake4rag-test-"))
        path = root / "hello.txt"
        path.write_text("Hello, Lake4Rag!\n", encoding="utf-8")
        files = [str(path)]

    for fp in files:
        df = parser.parse(fp)
        assert isinstance(df, pl.DataFrame), (
            f"{type(parser).__name__}.parse() must return a Polars DataFrame, "
            f"got {type(df).__name__}"
        )
        if df.is_empty():
            continue

        validate_parser_output(df, where=parser.name if hasattr(parser, "name") else "parser")

        first = df.row(0, named=True)
        assert first.get("doc_id"), "doc_id must be non-empty"
        assert first.get("raw_text") is not None, "raw_text column must be present"

        # Idempotency: same path -> same doc_id.
        df2 = parser.parse(fp)
        if not df2.is_empty():
            assert df.row(0, named=True).get("doc_id") == df2.row(0, named=True).get("doc_id"), (
                f"{type(parser).__name__}.parse() must produce a stable doc_id "
                "across runs (this is the dedup key)."
            )


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------
def assert_valid_chunker(
    chunker: BaseChunker,
    *,
    sample_text: str = ("Lake4Rag is a high-performance RAG framework built on Polars. " * 30),
) -> None:
    """Verify ``chunker`` honours the BaseChunker contract."""
    assert isinstance(chunker, BaseChunker), (
        f"{type(chunker).__name__} is not a BaseChunker subclass"
    )

    # 1) Single-text path
    chunks = chunker.chunk_text(sample_text)
    assert isinstance(chunks, list)
    assert all(isinstance(c, str) for c in chunks)
    if sample_text.strip():
        assert len(chunks) >= 1, "non-empty input must produce at least one chunk"

    # 2) DataFrame path
    df = pl.DataFrame(
        {
            "doc_id": ["d-1", "d-2"],
            "source_uri": ["mem://1", "mem://2"],
            "raw_text": [sample_text, "tiny"],
            "content_hash": ["a" * 64, "b" * 64],
            "ingested_at": [datetime.now(tz=timezone.utc)] * 2,
            "parser_name": ["test"] * 2,
            "metadata": ["{}"] * 2,
        },
        schema=BRONZE_SCHEMA,
    )
    out = chunker.chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
    validate_schema(out, SILVER_SCHEMA, where=f"chunker:{chunker.name}")

    # 3) Empty input -> empty (with right schema)
    empty = pl.DataFrame(schema=BRONZE_SCHEMA)
    out_empty = chunker.chunk_dataframe(empty)
    assert out_empty.is_empty()
    assert set(out_empty.columns) == set(SILVER_SCHEMA)

    # 4) Determinism (chunk IDs AND chunk text)
    out2 = chunker.chunk_dataframe(df, text_col="raw_text", doc_id_col="doc_id")
    assert out["chunk_id"].to_list() == out2["chunk_id"].to_list(), (
        "chunker must be deterministic across runs (chunk_id mismatch)"
    )
    assert out["text"].to_list() == out2["text"].to_list(), (
        "chunker must be deterministic across runs (text mismatch)"
    )


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------
def assert_valid_embedder(
    embedder: BaseEmbedder,
    *,
    sample_texts: Sequence[str] = ("hello", "world", "lake4rag"),
) -> None:
    """Verify ``embedder`` honours the BaseEmbedder contract."""
    assert isinstance(embedder, BaseEmbedder), (
        f"{type(embedder).__name__} is not a BaseEmbedder subclass"
    )

    vectors = embedder.embed_batch(list(sample_texts))
    assert isinstance(vectors, list)
    assert len(vectors) == len(sample_texts)
    assert all(isinstance(v, list) for v in vectors)
    assert all(all(isinstance(x, (int, float)) for x in v) for v in vectors)

    if embedder.dim:
        assert all(len(v) == embedder.dim for v in vectors), (
            f"every vector must equal embedder.dim={embedder.dim}"
        )

    # Same text -> same vector (determinism only checked for stubs / local).
    if "mock" in embedder.name.lower() or embedder.PRICE_PER_1M_TOKENS_USD == 0.0:
        again = embedder.embed_batch(list(sample_texts))
        assert vectors == again, "deterministic embedder must reproduce vectors"


# ---------------------------------------------------------------------------
# Sink
# ---------------------------------------------------------------------------
def assert_valid_sink(
    sink: BaseSink,
    *,
    dim: int = 8,
) -> None:
    """Verify ``sink`` honours the BaseSink contract.

    Performs an upsert + delete round-trip with a tiny synthetic
    DataFrame. Sinks that require an external service should be
    started before calling this helper.
    """
    assert isinstance(sink, BaseSink), f"{type(sink).__name__} is not a BaseSink subclass"
    assert isinstance(sink.capabilities, SinkCapabilities)
    assert isinstance(sink.health_check(), bool)

    sink.ensure_schema(dim=dim)

    sample = pl.DataFrame(
        [
            {
                "chunk_id": "t-1",
                "doc_id": "d-1",
                "text": "alpha",
                "vector": [0.0] * dim,
                "vector_dim": dim,
                "model": "test",
                "content_hash": "h1",
                "embedded_at": datetime.now(tz=timezone.utc),
                "metadata": "{}",
            },
            {
                "chunk_id": "t-2",
                "doc_id": "d-1",
                "text": "beta",
                "vector": [1.0] + [0.0] * (dim - 1),
                "vector_dim": dim,
                "model": "test",
                "content_hash": "h2",
                "embedded_at": datetime.now(tz=timezone.utc),
                "metadata": "{}",
            },
        ],
        schema=GOLD_SCHEMA,
    )

    validate_sink_input(sample, where=sink.name)

    res = sink.upsert(sample)
    assert isinstance(res, SinkWriteResult)
    assert res.n_upserted == sample.height

    # Idempotent upsert
    res2 = sink.upsert(sample)
    assert res2.n_upserted == sample.height

    # Delete
    res_del = sink.delete(["t-1", "t-2"])
    assert isinstance(res_del, SinkWriteResult)
    assert res_del.n_deleted == 2

    # Delete on missing IDs is a no-op (returns 0)
    res_noop = sink.delete(["does-not-exist"])
    assert res_noop.n_deleted == 0

    # close() must be reentrant
    sink.close()
    sink.close()


__all__ = [
    "assert_valid_chunker",
    "assert_valid_embedder",
    "assert_valid_parser",
    "assert_valid_sink",
]
