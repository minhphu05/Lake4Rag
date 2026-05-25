# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Smart batch packing for embedding API calls.

Naive batching ("just split the list every N items") wastes provider
capacity. ``pack_batches`` is a first-fit greedy bin-packer that
respects **both** per-request limits: the input count cap and the
total-token cap, and silently truncates any single oversize input.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol


class _LengthFn(Protocol):
    def __call__(self, text: str) -> int: ...


def whitespace_token_count(text: str) -> int:
    """Cheap fallback when no real tokeniser is available."""
    return len(text.split())


def pack_batches(
    texts: Iterable[str],
    *,
    max_inputs: int = 1024,
    max_tokens: int = 300_000,
    max_per_input: int = 8192,
    length_fn: _LengthFn = whitespace_token_count,
    truncate_fn: Callable[[str, int], str] | None = None,
) -> list[list[str]]:
    """Greedy bin-packer for embedding batches.

    Args:
        texts: Inputs to pack.
        max_inputs: Max number of inputs in a single batch.
        max_tokens: Max combined token count in a single batch.
        max_per_input: Max tokens for any single input -- inputs above
            this are truncated via ``truncate_fn`` (or silently kept
            at full size when ``truncate_fn`` is ``None``).
        length_fn: Token counter. Defaults to whitespace word count.
        truncate_fn: ``(text, max_tokens) -> shortened_text``. If
            ``None``, oversize inputs are kept untruncated and the
            caller is responsible for honouring provider limits.

    Returns:
        A list of batches, each batch a list of (possibly truncated) texts.
    """
    batches: list[list[str]] = []
    current: list[str] = []
    current_tok = 0

    for raw in texts:
        text = raw or ""
        n_tok = length_fn(text)

        if n_tok > max_per_input and truncate_fn is not None:
            text = truncate_fn(text, max_per_input)
            n_tok = length_fn(text)

        if current and (current_tok + n_tok > max_tokens or len(current) >= max_inputs):
            batches.append(current)
            current, current_tok = [], 0

        current.append(text)
        current_tok += n_tok

    if current:
        batches.append(current)
    return batches


__all__ = ["pack_batches", "whitespace_token_count"]
