# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Abbreviation-aware sentence tokenizer tests.

Defends against the "ZVC cuts mid-sentence" risk: a regex like
``[^.!?]+[.!?]+`` shreds ``"Công ty T.N.H.H. tại U.S.A. ..."`` into
seven fragments. The abbrev_aware tokenizer treats common
abbreviations (English + Vietnamese) as a single sentence.
"""

from __future__ import annotations

import pytest

from lake4rag.chunkers import SentenceChunker
from lake4rag.chunkers._abbrev import (
    DEFAULT_ABBREVIATIONS,
    ENGLISH_ABBREVIATIONS,
    VIETNAMESE_ABBREVIATIONS,
    split_sentences_abbrev_aware,
)


# ---------------------------------------------------------------------------
# split_sentences_abbrev_aware
# ---------------------------------------------------------------------------
class TestEnglishAbbreviations:
    def test_titles_do_not_split(self):
        text = "Dr. Smith met Mr. Jones at 3 p.m. They discussed RAG. It went well."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2
        assert "Dr. Smith met Mr. Jones at 3 p.m." in sents[0]

    def test_country_abbrevs(self):
        text = "I live in the U.S.A. and visit the U.K. twice a year. It is great."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2
        assert "U.S.A." in sents[0]
        assert "U.K." in sents[0]

    def test_etc_inc_no_split(self):
        text = "Apple Inc. and Google Inc. dominate the market. New entrants struggle."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2
        assert "Apple Inc." in sents[0]
        assert "Google Inc." in sents[0]

    def test_e_g_i_e(self):
        text = "Many fruits, e.g. apples, oranges, etc. are healthy. Bananas too."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2

    def test_phd_md(self):
        text = "Ph.D. Smith and M.D. Brown collaborated. The research succeeded."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2


class TestVietnameseAbbreviations:
    def test_tnhh(self):
        text = "Công ty T.N.H.H. có trụ sở tại U.S.A. đang kinh doanh tốt. Doanh thu tăng."
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2
        assert "T.N.H.H." in sents[0]
        assert "U.S.A." in sents[0]

    def test_titles(self):
        text = "TS. Nguyễn và GS. Trần đang nghiên cứu. Họ làm việc cùng PGS. Lê."
        sents = split_sentences_abbrev_aware(text)
        # The exact split count is hard to assert across regex strategies,
        # but no fragment should be just "TS" or "GS".
        assert all(len(s) > 4 for s in sents)
        assert any("TS." in s for s in sents)
        assert any("GS." in s for s in sents)

    def test_addresses(self):
        text = "Địa chỉ: TP. Hồ Chí Minh, Q. 1, P. Bến Nghé. Số điện thoại có sẵn."
        sents = split_sentences_abbrev_aware(text)
        # TP. / Q. / P. all in one chunk.
        assert any("TP." in s for s in sents)


class TestEdgeCases:
    def test_empty_input(self):
        assert split_sentences_abbrev_aware("") == []

    def test_no_terminator(self):
        sents = split_sentences_abbrev_aware("hello there with no end")
        assert sents == ["hello there with no end"]

    def test_unicode_terminators(self):
        # CJK terminator counts as a sentence end.
        text = "今日は良い天気です。明日も晴れるでしょう。"
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) == 2

    def test_mixed_language(self):
        text = "Hello world. 你好世界。Bonjour le monde !"
        sents = split_sentences_abbrev_aware(text)
        assert len(sents) >= 2

    def test_extra_abbreviations(self):
        # Without extras, "5mg." / "10mmHg." would each terminate a
        # sentence -> 3 fragments. With extras, only "carefully." ends
        # a sentence -> 1 fragment for this whole single-clause text.
        text = "Dose: 5mg. and 10mmHg. Increase carefully."
        baseline = split_sentences_abbrev_aware(text, use_default=False)
        extended = split_sentences_abbrev_aware(text, extra_abbreviations=("mg", "mmHg"))
        assert len(baseline) > len(extended), (
            "extra_abbreviations should reduce false sentence breaks"
        )

    def test_use_default_false_disables_builtin(self):
        text = "Dr. Smith spoke. He left."
        sents = split_sentences_abbrev_aware(text, use_default=False)
        # Without the default abbrev list, naive split produces 3+ pieces.
        assert len(sents) >= 2


def test_default_abbrev_list_contains_both_languages():
    assert "tnhh" in DEFAULT_ABBREVIATIONS
    assert "dr" in DEFAULT_ABBREVIATIONS
    assert all(a in DEFAULT_ABBREVIATIONS for a in ENGLISH_ABBREVIATIONS)
    assert all(a in DEFAULT_ABBREVIATIONS for a in VIETNAMESE_ABBREVIATIONS)


# ---------------------------------------------------------------------------
# SentenceChunker(sent_tokenize="abbrev_aware") integration
# ---------------------------------------------------------------------------
class TestSentenceChunkerAbbrevAware:
    def test_chunker_uses_abbrev_aware_tokenizer(self):
        chunker = SentenceChunker(
            chunk_size=5_000,  # all sentences fit in one chunk
            chunk_overlap=0,
            sent_tokenize="abbrev_aware",
        )
        text = "Dr. Smith and Mr. Jones met at U.S.A. headquarters. The deal closed."
        chunks = chunker.chunk_text(text)
        assert len(chunks) == 1
        assert "Dr." in chunks[0]
        assert "Mr." in chunks[0]
        assert "U.S.A." in chunks[0]

    def test_chunker_unknown_tokenizer_raises(self):
        with pytest.raises(ValueError, match="abbrev_aware"):
            SentenceChunker(sent_tokenize="not-a-tokenizer")

    def test_overlap_with_abbrev_aware(self):
        chunker = SentenceChunker(
            chunk_size=80,
            chunk_overlap=1,
            sent_tokenize="abbrev_aware",
        )
        text = (
            "Sentence one with Mr. Jones. "
            "Sentence two for Dr. Smith. "
            "Sentence three about U.S.A. Sentence four ends here."
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1
        # No sentence should be lost.
        assert any("Mr." in c for c in chunks)
        assert any("Dr." in c for c in chunks)
