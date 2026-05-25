# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Canonical Polars schemas for every Medallion layer.

These are the *only* schemas the framework persists to disk. Any custom
``BaseParser`` / ``BaseChunker`` / ``BaseEmbedder`` / ``BaseSink``
implementation MUST return DataFrames that conform to the corresponding
schema below. The storage layer validates this at write time and raises
a :class:`SchemaError` on mismatch.

Naming follows the research interface specs:

* Parser output  : ``doc_id``, ``raw_text``, ``metadata`` (Struct)
* Bronze         : adds ``source_uri``, ``content_hash``, ``ingested_at``,
                   ``parser_name``
* Silver         : ``chunk_id``, ``doc_id``, ``chunk_index``, ``text``,
                   ``content_hash``, ``source_doc_hash``, ...
* Gold           : adds ``vector`` (List[Float32]), ``vector_dim``,
                   ``model``, ``embedded_at``
* Sink contract  : ``chunk_id``, ``text``, ``vector``, ``metadata``,
                   optional ``document_id``, ``updated_at``, ``_op``

We deliberately keep the schemas small and explicit so that:

1. Delta tables stay schema-stable across versions (no surprise column
   additions break time-travel queries).
2. The CDF (Change Data Feed) consumed by sinks has a predictable shape.
3. Users who roll their own components have a clear contract.
"""

from __future__ import annotations

from typing import Any, Final

import polars as pl


class SchemaError(ValueError):
    """Raised when a DataFrame does not match the expected schema."""


# ---------------------------------------------------------------------------
# Parser output (what `BaseParser.parse()` must return)
# ---------------------------------------------------------------------------
#
# Per research file `04_document_parsers/11-parser-interface-design.md`,
# `metadata` is a Polars Struct with three required fields plus optional
# parser-specific fields. We keep a fallback Utf8-encoded JSON form for
# parsers that prefer not to declare their schema -- the dispatcher /
# helper functions normalise both shapes.

#: Required keys for every parser's metadata struct.
PARSER_METADATA_REQUIRED: Final[tuple[str, ...]] = (
    "parser",
    "source_path",
    "content_type",
)

PARSER_OUTPUT_SCHEMA: Final[dict[str, pl.DataType]] = {
    "doc_id": pl.Utf8,
    "raw_text": pl.Utf8,
    # Metadata may be ``Utf8`` (JSON-encoded) or ``Struct`` -- both are
    # accepted by :func:`validate_schema`.
    "metadata": pl.Utf8,
}


# ---------------------------------------------------------------------------
# Bronze (one row per ingested document)
# ---------------------------------------------------------------------------
BRONZE_SCHEMA: Final[dict[str, pl.DataType]] = {
    "doc_id": pl.Utf8,
    "source_uri": pl.Utf8,
    "raw_text": pl.Utf8,
    "content_hash": pl.Utf8,  # sha256 of raw_text
    "ingested_at": pl.Datetime("us", time_zone="UTC"),
    "parser_name": pl.Utf8,
    "metadata": pl.Utf8,
}


# ---------------------------------------------------------------------------
# Silver (one row per chunk)
# ---------------------------------------------------------------------------
SILVER_SCHEMA: Final[dict[str, pl.DataType]] = {
    "chunk_id": pl.Utf8,  # f"{doc_id}::{chunk_index:06d}"
    "doc_id": pl.Utf8,
    "chunk_index": pl.UInt32,
    "text": pl.Utf8,
    "token_count": pl.UInt32,
    "char_count": pl.UInt32,
    "content_hash": pl.Utf8,  # sha256 of text (drives embedder dedup)
    "source_doc_hash": pl.Utf8,  # parent Bronze hash, for cascading deletes
    "processed_at": pl.Datetime("us", time_zone="UTC"),
    "processor_name": pl.Utf8,
    "metadata": pl.Utf8,
}


# ---------------------------------------------------------------------------
# Gold (one row per embedded chunk - SOURCE OF TRUTH for sinks)
# ---------------------------------------------------------------------------
GOLD_SCHEMA: Final[dict[str, pl.DataType]] = {
    "chunk_id": pl.Utf8,
    "doc_id": pl.Utf8,
    "text": pl.Utf8,
    "vector": pl.List(pl.Float32),
    "vector_dim": pl.UInt32,
    "model": pl.Utf8,
    "content_hash": pl.Utf8,
    "embedded_at": pl.Datetime("us", time_zone="UTC"),
    "metadata": pl.Utf8,
}


# ---------------------------------------------------------------------------
# Quarantine (Dead Letter Queue) - one row per parser failure
# ---------------------------------------------------------------------------
#
# When a custom parser raises, the framework MUST NOT crash the rest of
# the batch. Instead it captures the failure into a Delta table that
# operators can inspect, fix, and re-queue. The schema is intentionally
# rich: a five-PB lake of legal docs needs full root-cause data on every
# failure, not just an error string.
QUARANTINE_SCHEMA: Final[dict[str, pl.DataType]] = {
    "source_uri": pl.Utf8,  # original ingestor URI
    "doc_id": pl.Utf8,  # suggested doc id (may be empty)
    "parser_name": pl.Utf8,  # which parser blew up
    "error_type": pl.Utf8,  # exception class (e.g. ValueError)
    "error_message": pl.Utf8,  # exc.args[0] / str(exc)
    "stack_trace": pl.Utf8,  # full traceback for forensics
    "quarantined_at": pl.Datetime("us", time_zone="UTC"),
    "metadata": pl.Utf8,  # ingestor metadata as JSON
    "retry_count": pl.UInt32,  # 0 on first quarantine
}


# ---------------------------------------------------------------------------
# Sink contract (what BaseSink.upsert receives)
# ---------------------------------------------------------------------------
#
# A sink may receive a strict superset of these columns; it just picks
# what it needs. Missing optional columns are tolerated; missing required
# columns raise :class:`SchemaError`.
SINK_REQUIRED: Final[tuple[str, ...]] = ("chunk_id", "text", "vector")
SINK_OPTIONAL: Final[tuple[str, ...]] = (
    "doc_id",
    "metadata",
    "model",
    "content_hash",
    "embedded_at",
    "updated_at",
    "_op",
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def validate_schema(df: pl.DataFrame, expected: dict[str, pl.DataType], *, where: str) -> None:
    """Validate that ``df`` has the expected columns and dtypes.

    We only check that the *required* columns are present with a
    *compatible* dtype. Extra columns are allowed (and silently
    dropped by the storage layer when writing).

    Args:
        df: The DataFrame to validate.
        expected: The expected schema mapping.
        where: Free-form label for the error message (e.g. ``"BronzeIngest"``).

    Raises:
        SchemaError: if any required column is missing or has an
            incompatible dtype.
    """
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise SchemaError(
            f"[{where}] DataFrame is missing required columns: {missing}. Got: {df.columns}"
        )

    actual = dict(zip(df.columns, df.dtypes, strict=False))
    for col, want in expected.items():
        got = actual[col]
        if not _dtype_compatible(got, want):
            raise SchemaError(f"[{where}] Column '{col}' has dtype {got}, expected {want}.")


def validate_parser_output(df: pl.DataFrame, *, where: str = "parser") -> None:
    """Strict validation of a :class:`BaseParser.parse` return value.

    Checks the three canonical columns and -- if metadata is a
    Struct -- the three required metadata keys.
    """
    validate_schema(df, PARSER_OUTPUT_SCHEMA, where=where)

    if "metadata" not in df.columns:
        return

    dtype = df.schema["metadata"]
    if isinstance(dtype, pl.Struct):
        struct_fields = {f.name for f in dtype.fields}
        missing_keys = [k for k in PARSER_METADATA_REQUIRED if k not in struct_fields]
        if missing_keys:
            raise SchemaError(
                f"[{where}] metadata Struct is missing required keys: {missing_keys}. "
                f"Required: {list(PARSER_METADATA_REQUIRED)}"
            )


def validate_sink_input(df: pl.DataFrame, *, where: str = "sink") -> None:
    """Validate the DataFrame handed to :meth:`BaseSink.upsert`."""
    missing = [c for c in SINK_REQUIRED if c not in df.columns]
    if missing:
        raise SchemaError(
            f"[{where}] sink input is missing required columns: {missing}. "
            f"Required: {list(SINK_REQUIRED)}; got: {df.columns}"
        )


def _dtype_compatible(got: pl.DataType, want: pl.DataType) -> bool:
    """Loosely compare Polars dtypes.

    We accept any ``Utf8``/``String`` variant for string fields, any
    integer type for ``UInt32`` / ``Int32`` slots, and any ``Struct``
    in place of an expected ``Utf8`` metadata column (so parsers may
    return the richer Struct form).
    """
    if got == want:
        return True

    string_types = {pl.Utf8, pl.String}
    if want in string_types and got in string_types:
        return True

    # Allow Struct-typed metadata where the schema requests Utf8 (JSON form).
    if want in string_types and isinstance(got, pl.Struct):
        return True

    integer_types = {
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
    }
    if want in integer_types and got in integer_types:
        return True

    if isinstance(want, pl.List) and isinstance(got, pl.List):
        return _dtype_compatible(got.inner, want.inner)

    # Arrow FixedSizeList (Polars Array) is a more specific form of List;
    # treat them as compatible when the element types match. This lets the
    # storage layer write `vector` as Array<Float32, dim> for Parquet
    # density even though the in-memory schema declares List<Float32>.
    if isinstance(want, pl.List) and isinstance(got, pl.Array):
        return _dtype_compatible(got.inner, want.inner)
    if isinstance(want, pl.Array) and isinstance(got, pl.List):
        return _dtype_compatible(got.inner, want.inner)
    if isinstance(want, pl.Array) and isinstance(got, pl.Array):
        return _dtype_compatible(got.inner, want.inner)

    return bool(isinstance(want, pl.Datetime) and isinstance(got, pl.Datetime))


# ---------------------------------------------------------------------------
# Metadata helpers (Struct <-> JSON normalisation)
# ---------------------------------------------------------------------------
def normalise_metadata_to_json(df: pl.DataFrame, col: str = "metadata") -> pl.DataFrame:
    """Coerce a Struct ``metadata`` column to its JSON-string form.

    Useful at the Bronze write boundary so the on-disk Delta table has a
    stable Utf8 metadata column regardless of which parser produced it.
    """
    if col not in df.columns:
        return df
    if isinstance(df.schema[col], pl.Struct):
        return df.with_columns(pl.col(col).struct.json_encode().alias(col))
    return df


def required_metadata_keys() -> tuple[str, ...]:
    """Return the tuple of metadata keys every parser must populate."""
    return PARSER_METADATA_REQUIRED


def merge_metadata(base: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge two metadata dicts, ``extra`` wins on key collision."""
    out: dict[str, Any] = dict(base or {})
    out.update(extra or {})
    return out
