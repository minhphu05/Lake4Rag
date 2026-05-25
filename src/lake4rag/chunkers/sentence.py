# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Sentence-based chunker.

Pack sentences into chunks of approximately ``chunk_size`` characters
(or tokens, with a custom ``length_function``). Never splits a
sentence in half (unless the sentence itself is bigger than
``chunk_size``, in which case it falls back to a hard character cut).

Sentence segmentation is pluggable via ``sent_tokenize``:

* ``"regex"`` (default, dependency-free) -- a sane regex covering
  ``. ! ? \\n`` plus CJK ``。 ！ ？``.
* ``"abbrev_aware"`` -- regex with a built-in English + Vietnamese
  abbreviation list, so ``"Công ty T.N.H.H. tại U.S.A. ..."`` is one
  sentence, not seven fragments. Negative-lookbehind via masking.
* ``"nltk"``                              -- NLTK Punkt (English et al.).
* ``"blingfire"``                         -- Microsoft BlingFire (fastest).
* ``"underthesea"``                       -- Vietnamese-specialised.
* any callable ``str -> list[str]``       -- bring your own.

Multilingual support is *user-supplied*: pass the right tokeniser for
your corpus and Lake4Rag handles the chunk packing.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from lake4rag.chunkers._abbrev import split_sentences_abbrev_aware
from lake4rag.chunkers.base import BaseChunker
from lake4rag.chunkers.recursive import _resolve_length
from lake4rag.chunkers.registry import register_chunker

# Default regex sentence tokenizer covering Latin + CJK terminal punctuation.
_SENT_RE = re.compile(r"[^.!?\n。！？]+[.!?\n。！？]+|[^.!?\n。！？]+$", re.UNICODE)


@register_chunker("sentence")
class SentenceChunker(BaseChunker):
    """Pack sentences up to a length budget without splitting them.

    Args:
        chunk_size: Target maximum chunk length, measured by
            ``length_function``.
        chunk_overlap: Number of trailing **sentences** to repeat at
            the start of the next chunk.
        length_function: ``"chars"`` (default), ``"tiktoken"``,
            ``"hf:<repo>"``, or a callable ``str -> int``.
        sent_tokenize: ``"regex"`` (default), ``"nltk"``,
            ``"blingfire"``, ``"underthesea"``, or a callable
            ``str -> list[str]``.
        min_chunk_size: Drop chunks smaller than this.
    """

    name = "sentence"

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 1,
        length_function: str | Callable[[str], int] = "chars",
        sent_tokenize: str | Callable[[str], list[str]] = "regex",
        min_chunk_size: int = 1,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap (sentences) must be >= 0")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self._length = _resolve_length(length_function)
        self._sent_tokenize = _resolve_sentence_tokenizer(sent_tokenize)

    # ------------------------------------------------------------------
    def chunk_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        sentences = [s.strip() for s in self._sent_tokenize(text) if s and s.strip()]
        if not sentences:
            return []

        chunks: list[str] = []
        buf: list[str] = []
        buf_len = 0

        for sent in sentences:
            slen = self._length(sent)
            if slen > self.chunk_size:
                if buf:
                    chunks.append(self._join(buf))
                    buf, buf_len = [], 0
                chunks.extend(self._hard_split(sent))
                continue

            if buf and buf_len + slen + 1 > self.chunk_size:
                chunks.append(self._join(buf))
                if self.chunk_overlap > 0:
                    buf = buf[-self.chunk_overlap :]
                    buf_len = sum(self._length(b) for b in buf)
                else:
                    buf, buf_len = [], 0

            buf.append(sent)
            buf_len += slen + 1

        if buf:
            chunks.append(self._join(buf))

        return [c for c in chunks if self._length(c) >= self.min_chunk_size]

    # ------------------------------------------------------------------
    @staticmethod
    def _join(sentences: list[str]) -> str:
        return " ".join(sentences).strip()

    def _hard_split(self, text: str) -> list[str]:
        size = self.chunk_size
        return [text[i : i + size] for i in range(0, len(text), size)]


# ---------------------------------------------------------------------------
def _resolve_sentence_tokenizer(
    spec: str | Callable[[str], list[str]],
) -> Callable[[str], list[str]]:
    """Resolve the ``sent_tokenize`` argument."""
    if callable(spec):
        return spec

    if spec == "regex":
        return lambda t: _SENT_RE.findall(t)

    if spec == "abbrev_aware":
        return split_sentences_abbrev_aware

    if spec == "nltk":
        try:
            import nltk  # noqa: F401
            from nltk.tokenize import sent_tokenize as nltk_sent_tokenize
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "sent_tokenize='nltk' requires NLTK: pip install nltk; "
                "and `python -c \"import nltk; nltk.download('punkt_tab')\"`"
            ) from e
        return lambda t: list(nltk_sent_tokenize(t))

    if spec == "blingfire":
        try:
            from blingfire import text_to_sentences
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "sent_tokenize='blingfire' requires the 'blingfire' package: pip install blingfire"
            ) from e
        return lambda t: [s for s in text_to_sentences(t).split("\n") if s]

    if spec == "underthesea":
        try:
            from underthesea import sent_tokenize as vi_sent_tokenize
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "sent_tokenize='underthesea' requires Vietnamese NLP lib: pip install underthesea"
            ) from e
        return vi_sent_tokenize

    raise ValueError(
        f"Unknown sent_tokenize: {spec!r}. Use 'regex', 'abbrev_aware', "
        "'nltk', 'blingfire', 'underthesea', or pass a callable."
    )


__all__ = ["SentenceChunker"]
