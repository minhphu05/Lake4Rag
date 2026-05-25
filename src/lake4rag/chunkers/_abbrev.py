# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abbreviation-aware sentence tokenizer.

The naive regex ``r"[^.!?]+[.!?]+"`` mangles real-world text with
abbreviations: ``"Công ty T.N.H.H. có trụ sở tại U.S.A."`` becomes
six fragments instead of one sentence.

This module provides :func:`split_sentences_abbrev_aware` which
recognises common English and Vietnamese abbreviations via a two-pass
strategy:

1. **Mask abbreviations** -- temporarily replace the dot with a
   sentinel that the splitter cannot match.
2. **Split** the masked text on real sentence terminators.
3. **Restore** the dots in each output sentence.

The list is intentionally extensible: callers can pass extra
abbreviations to ``extra_abbreviations`` for domain-specific
vocabulary (medical, legal, accounting).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# ---------------------------------------------------------------------------
# Default abbreviation lists (lowercase; matched case-insensitively)
# ---------------------------------------------------------------------------
ENGLISH_ABBREVIATIONS: tuple[str, ...] = (
    # Personal titles
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "rev",
    "fr",
    "st",
    "hon",
    "gen",
    "col",
    "maj",
    "capt",
    "lt",
    "sgt",
    # Common Latin / English shortenings
    "etc",
    "vs",
    "no",
    "viz",
    "ca",
    "e.g",
    "i.e",
    "et al",
    # Time / date
    "a.m",
    "p.m",
    "am",
    "pm",
    # Geography / countries
    "u.s",
    "u.s.a",
    "u.k",
    "u.n",
    "e.u",
    # Business / org
    "inc",
    "ltd",
    "co",
    "corp",
    "llc",
    "plc",
    "gmbh",
    # Education / academic
    "ph.d",
    "m.d",
    "b.a",
    "m.a",
    "b.sc",
    "m.sc",
)

VIETNAMESE_ABBREVIATIONS: tuple[str, ...] = (
    "tp",
    "tps",
    "q",
    "p",
    "h",  # Thành phố / Quận / Phường / Huyện
    "ts",
    "gs",
    "pgs",
    "ths",
    "ks",
    "bs",
    "cn",
    "kts",
    "tnhh",
    "t.n.h.h",
    "ctcp",
    "cp",
    "dn",
    "hđqt",
    "tgđ",
    "đt",
    "đc",
    "stt",
    "kg",
    "tk",
    "vn",
    "vd",
    "vv",
    "tt",
)

DEFAULT_ABBREVIATIONS: tuple[str, ...] = ENGLISH_ABBREVIATIONS + VIETNAMESE_ABBREVIATIONS


# ---------------------------------------------------------------------------
# Pre-compiled regexes
#
# The splitter matches at:
#   - any whitespace following a Latin terminator ``. ! ?``
#   - OR immediately after a CJK terminator ``。 ！ ？`` (no whitespace
#     required because CJK doesn't separate sentences with spaces).
# Closing quotes / brackets right after the terminator are tolerated.
# ---------------------------------------------------------------------------
_SENT_END = re.compile(
    r"""
    (?:
        (?<=[\.!?])           # Latin terminator
        ["\)\]'»”’]*           # optional closing punctuation
        \s+                    # mandatory whitespace
        |
        (?<=[。！？])          # CJK terminator -- split right after, no \s+
        ["\)\]'»”’」』）]*
    )
    """,
    re.UNICODE | re.VERBOSE,
)

# Marker that survives the splitter regex (no terminator chars in it).
_DOT_MARK = "\u0001LAKE4RAG_DOT\u0001"


def _build_abbrev_pattern(abbrevs: Iterable[str]) -> re.Pattern[str]:
    """Compile a regex matching ``<abbrev><dot>`` (case-insensitive).

    The look-behind is "no letter immediately before" -- this allows
    abbreviations attached to digits (``"5mg."``) to be detected as
    units, while still rejecting word-internal matches
    (``"magazine."`` does NOT match abbrev ``"mg"`` because the ``a``
    before ``mg`` is a letter).
    """
    sorted_abbrevs = sorted({a.lower() for a in abbrevs}, key=len, reverse=True)
    parts = [re.escape(a) for a in sorted_abbrevs]
    return re.compile(
        r"(?<![A-Za-zÀ-ỹ])(" + "|".join(parts) + r")\.",
        re.IGNORECASE | re.UNICODE,
    )


def split_sentences_abbrev_aware(
    text: str,
    *,
    extra_abbreviations: Iterable[str] | None = None,
    use_default: bool = True,
) -> list[str]:
    """Split ``text`` into sentences, respecting abbreviations.

    Args:
        text: Input string. Multilingual is supported (handles Latin
            ``.!?`` and CJK ``。！？`` terminators).
        extra_abbreviations: Domain-specific abbreviations to add on
            top of the default list (e.g. ``("mg", "mmHg")`` for
            medical text).
        use_default: When ``False``, only ``extra_abbreviations`` is
            considered. Useful when the default list interferes with
            your corpus.

    Returns:
        A list of sentences with whitespace preserved on each side.
        Empty input returns an empty list.
    """
    if not text:
        return []

    abbrevs: tuple[str, ...] = ()
    if use_default:
        abbrevs = DEFAULT_ABBREVIATIONS
    if extra_abbreviations:
        abbrevs = tuple(abbrevs) + tuple(a.lower() for a in extra_abbreviations)

    if abbrevs:
        pattern = _build_abbrev_pattern(abbrevs)
        # Replace "u.s.a." -> "u\x01LAKE4RAG_DOT\x01s\x01LAKE4RAG_DOT\x01a\x01LAKE4RAG_DOT\x01"
        # so the sentence splitter cannot match the masked dots.
        masked = _mask_internal_dots(text, pattern)
    else:
        masked = text

    pieces = _SENT_END.split(masked)
    result: list[str] = []
    for piece in pieces:
        s = piece.replace(_DOT_MARK, ".").strip()
        if s:
            result.append(s)
    return result


def _mask_internal_dots(text: str, abbrev_pattern: re.Pattern[str]) -> str:
    """Replace abbreviation-internal dots with the sentinel marker.

    Iterates so that nested abbreviations like ``Ph.D.`` mask both
    dots, not just the first one.
    """

    # First pass: any matched <abbrev><dot> -> insert mark
    def _swap(match: re.Match[str]) -> str:
        return match.group(1) + _DOT_MARK

    prev = ""
    out = text
    while out != prev:
        prev = out
        out = abbrev_pattern.sub(_swap, out)
    return out


__all__ = [
    "DEFAULT_ABBREVIATIONS",
    "ENGLISH_ABBREVIATIONS",
    "VIETNAMESE_ABBREVIATIONS",
    "split_sentences_abbrev_aware",
]
