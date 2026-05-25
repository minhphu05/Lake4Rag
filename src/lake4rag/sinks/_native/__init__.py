# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Internal: vector search engines used by :class:`NativeLakeSink`.

Two engines ship out of the box:

* :class:`BruteForceEngine` -- exact KNN via NumPy SIMD dot products.
  No optional dependencies. Best for corpora up to ~1M vectors.
* :class:`HNSWEngine`       -- approximate KNN via USearch (Rust HNSW).
  Pulls the ``lake4rag[native_lake]`` extra. Best for corpora of
  10M+ vectors where loading every vector into RAM is impractical.

Engines are deliberately *not* part of the public API -- users
configure :class:`NativeLakeSink` via the ``engine="brute_force"|
"hnsw"|"auto"`` knob, never the engine class directly.
"""

from __future__ import annotations

from lake4rag.sinks._native.base import SearchEngine, build_filter_mask
from lake4rag.sinks._native.brute_force import BruteForceEngine

__all__ = [
    "BruteForceEngine",
    "SearchEngine",
    "build_filter_mask",
]


def __getattr__(name: str):  # PEP 562: lazy load HNSW engine
    if name == "HNSWEngine":
        from lake4rag.sinks._native.hnsw import HNSWEngine

        return HNSWEngine
    raise AttributeError(f"module 'lake4rag.sinks._native' has no attribute {name!r}")
