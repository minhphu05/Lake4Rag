# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Recursive character chunker -- Lake4Rag's general-purpose default.

Algorithm: try the largest semantic separator (paragraph break ``\\n\\n``)
first; recurse to finer separators (line, sentence, word, character)
only when chunks are still too large. This produces chunks that respect
paragraph and sentence boundaries while staying close to ``chunk_size``.

Adapted from LangChain's ``RecursiveCharacterTextSplitter`` algorithm,
re-implemented dependency-free, vectorized over documents via Polars
``map_elements``. Supports pluggable ``length_function`` -- one of
``"chars"`` (default), ``"tiktoken"`` (optional extra), ``"hf:..."``
(any HuggingFace tokenizer), or any callable ``str -> int``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.registry import register_chunker

if TYPE_CHECKING:
    from lake4rag.chunkers.language import Language

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    ", ",
    " ",
    "",
)


@register_chunker("recursive")
@register_chunker("recursive_character")
class RecursiveCharacterChunker(BaseChunker):
    """Recursive character text splitter.

    Args:
        chunk_size: Target maximum chunk length, measured by
            ``length_function``.
        chunk_overlap: Overlap between consecutive chunks (same unit
            as ``chunk_size``). Must be ``< chunk_size``.
        separators: Ordered list of strings to try, biggest to
            smallest.
        length_function: One of ``"chars"`` (default), ``"tiktoken"``,
            ``"hf:<repo_id>"`` or any callable ``str -> int``.
        keep_separator: Re-attach the matching separator to chunks so
            joined text reads naturally.
    """

    name = "recursive"

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: tuple[str, ...] | list[str] | None = None,
        length_function: str | Callable[[str], int] = "chars",
        keep_separator: bool = True,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators) if separators else DEFAULT_SEPARATORS
        self.keep_separator = keep_separator
        self._length = _resolve_length(length_function)
        self.length_function = length_function

    # ------------------------------------------------------------------
    @classmethod
    def from_language(
        cls,
        language: Language,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        length_function: str | Callable[[str], int] = "chars",
        keep_separator: bool = True,
    ) -> RecursiveCharacterChunker:
        """Build a chunker tuned for a specific source-code language.

        Equivalent to LangChain's
        ``RecursiveCharacterTextSplitter.from_language(...)`` but keeps
        all of Lake4Rag's Polars-vectorised goodies. The language
        registry lives in :mod:`lake4rag.chunkers.language`.

        Example::

            from lake4rag.chunkers import RecursiveCharacterChunker, Language
            chunker = RecursiveCharacterChunker.from_language(
                Language.PYTHON, chunk_size=512, chunk_overlap=64
            )
        """
        from lake4rag.chunkers.language import Language as _Language
        from lake4rag.chunkers.language import get_separators_for_language

        if not isinstance(language, _Language):
            raise TypeError(
                f"language must be a lake4rag.chunkers.Language enum, got {type(language).__name__}"
            )
        return cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=tuple(get_separators_for_language(language)),
            length_function=length_function,
            keep_separator=keep_separator,
        )

    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        text = text.strip()
        if not text:
            return []
        if self._length(text) <= self.chunk_size:
            return [text]
        return _recursive_split(
            text,
            list(self.separators),
            self.chunk_size,
            self.chunk_overlap,
            self._length,
            self.keep_separator,
        )


# ---------------------------------------------------------------------------
# Pure functions used by the chunker (also reusable in tests)
# ---------------------------------------------------------------------------
def _resolve_length(spec: str | Callable[[str], int]) -> Callable[[str], int]:
    if callable(spec):
        return spec

    if spec == "chars":
        return len

    if spec == "tiktoken":
        try:
            import tiktoken
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "length_function='tiktoken' requires the 'tokenizers' extra. "
                "Install with: pip install 'lake4rag[tokenizers]'"
            ) from e
        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: len(enc.encode(s, disallowed_special=()))

    if isinstance(spec, str) and spec.startswith("hf:"):
        try:
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "length_function='hf:<repo>' requires the 'tokenizers' library: "
                "pip install tokenizers"
            ) from e
        tok = Tokenizer.from_pretrained(spec.split(":", 1)[1])
        return lambda s: len(tok.encode(s, add_special_tokens=False).ids)

    raise ValueError(f"Unknown length_function: {spec!r}")


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
    chunk_overlap: int,
    length_fn: Callable[[str], int],
    keep_separator: bool,
) -> list[str]:
    """Pure-Python recursive splitter.

    Picks the first separator that appears in ``text`` and splits on
    it. Pieces below ``chunk_size`` are merged greedily; oversize
    pieces recurse into the next finer separator. The empty separator
    ``""`` triggers a hard character-level fallback.
    """
    if not text:
        return []

    separator = separators[-1]
    new_separators: list[str] = []
    for i, sep in enumerate(separators):
        if sep == "":
            separator = sep
            break
        if sep in text:
            separator = sep
            new_separators = separators[i + 1 :]
            break

    splits = _split_with_separator(text, separator, keep_separator)

    final: list[str] = []
    good: list[str] = []
    for piece in splits:
        if length_fn(piece) < chunk_size:
            good.append(piece)
            continue
        if good:
            final.extend(_merge(good, separator, chunk_size, chunk_overlap, length_fn))
            good = []
        if not new_separators:
            final.append(piece)
        else:
            final.extend(
                _recursive_split(
                    piece,
                    new_separators,
                    chunk_size,
                    chunk_overlap,
                    length_fn,
                    keep_separator,
                )
            )
    if good:
        final.extend(_merge(good, separator, chunk_size, chunk_overlap, length_fn))
    return [c for c in final if c.strip()]


def _split_with_separator(text: str, sep: str, keep: bool) -> list[str]:
    if sep == "":
        return list(text)
    parts = text.split(sep)
    if not keep or len(parts) <= 1:
        return parts
    out = [parts[0]]
    for p in parts[1:]:
        out.append(sep + p)
    return out


def _merge(
    splits: list[str],
    sep: str,
    chunk_size: int,
    chunk_overlap: int,
    length_fn: Callable[[str], int],
) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    sep_len = length_fn(sep) if sep else 0

    for s in splits:
        slen = length_fn(s)
        if cur and cur_len + slen + (sep_len if cur else 0) > chunk_size:
            out.append("".join(cur).strip() if not sep else sep.join(cur).strip())
            while cur and cur_len > chunk_overlap:
                head = cur.pop(0)
                cur_len -= length_fn(head) + (sep_len if cur else 0)
        cur.append(s)
        cur_len += slen + (sep_len if len(cur) > 1 else 0)

    if cur:
        out.append("".join(cur).strip() if not sep else sep.join(cur).strip())

    return [c for c in out if c]


__all__ = ["DEFAULT_SEPARATORS", "RecursiveCharacterChunker"]
