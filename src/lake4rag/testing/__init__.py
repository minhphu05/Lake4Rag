# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Testing helpers shipped with Lake4Rag.

This subpackage exists so users writing **custom** parsers /
chunkers / embedders / sinks can verify their implementations satisfy
the framework's contracts without copy-pasting tests from our
repository.

The two flavours of helper are:

* ``assert_valid_*`` -- single-call assertions that call the
  implementation against a tiny synthetic input and validate every
  invariant. Use these as the first test in any custom subclass'
  test module.

* ``ConformanceMixin`` classes -- pytest mixin test classes that
  expose a deeper conformance suite (idempotency, schema
  preservation, error handling). Use these to plug a custom
  implementation into ``pytest`` for free.
"""

from __future__ import annotations

from lake4rag.testing.conformance import (
    BaseChunkerConformance,
    BaseEmbedderConformance,
    BaseParserConformance,
    BaseSinkConformance,
    sample_bronze_df,
    sample_gold_df,
    sample_silver_df,
)
from lake4rag.testing.helpers import (
    assert_valid_chunker,
    assert_valid_embedder,
    assert_valid_parser,
    assert_valid_sink,
)

__all__ = [
    "BaseChunkerConformance",
    "BaseEmbedderConformance",
    "BaseParserConformance",
    "BaseSinkConformance",
    "assert_valid_chunker",
    "assert_valid_embedder",
    "assert_valid_parser",
    "assert_valid_sink",
    "sample_bronze_df",
    "sample_gold_df",
    "sample_silver_df",
]
