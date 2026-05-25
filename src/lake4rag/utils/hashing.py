# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Stable, content-addressed hashing helpers.

Lake4Rag uses SHA-256 of the *normalised* text to:

* Deduplicate ingested files (Bronze).
* Detect changes between runs (Silver).
* Decide whether an embedding stored in Gold can be reused.

The exact normalisation is documented here so that custom parsers can
match it if they ever need to compute hashes themselves.
"""

from __future__ import annotations

import hashlib
import unicodedata


def stable_text_hash(text: str) -> str:
    """Return a stable SHA-256 hex digest for the given text.

    The text is first NFC-normalised (so `"é"` and `"e\u0301"` collide)
    and stripped of leading / trailing whitespace.

    Args:
        text: Arbitrary unicode string.

    Returns:
        A 64-character hex digest. Empty / None input returns the digest
        of the empty string, which is treated as a sentinel (and skipped
        by the ingestor).
    """
    if not text:
        return hashlib.sha256(b"").hexdigest()
    normalised = unicodedata.normalize("NFC", text).strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def stable_bytes_hash(data: bytes) -> str:
    """Return a stable SHA-256 hex digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def chunk_id(doc_id: str, index: int) -> str:
    """Deterministic chunk identifier.

    The format is ``"{doc_id}::{index:06d}"`` so chunks of the same
    document sort lexically by chunk index. 6 digits is enough for
    documents up to ~1 million chunks (roughly a 500 MB plain-text book
    chunked at 512 chars).
    """
    return f"{doc_id}::{index:06d}"
