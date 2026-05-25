# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""03 - Bring Your Own Parser (BYOP).

Implements a tiny custom parser that:
  - emits one Bronze row per HTML <article>...</article> block,
  - extracts a title from the first <h1>...</h1> inside each article,
  - records the article number in `metadata`.

This is the canonical pattern: Lake4Rag does not bundle docling /
unstructured / Textract / etc. -- you bring whatever heavy library you
need, wrap it in a `BaseParser` subclass, and plug it in.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

import polars as pl

from lake4rag import RAGPipeline
from lake4rag.embedder import HashEmbedder
from lake4rag.parsers import BaseParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import InMemorySink

_ARTICLE_RE = re.compile(r"<article[^>]*>(.*?)</article>", re.IGNORECASE | re.DOTALL)
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


class HtmlArticleParser(BaseParser):
    """Split a single HTML file into one Bronze row per <article> block."""

    name = "html_article"

    def supports(self, file_path: str) -> bool:
        return file_path.lower().endswith((".html", ".htm"))

    def parse(self, file_path: str) -> pl.DataFrame:
        html = Path(file_path).read_text(encoding="utf-8")
        articles = _ARTICLE_RE.findall(html)

        doc_ids: list[str] = []
        texts: list[str] = []
        metas: list[str] = []

        for i, article_html in enumerate(articles):
            title_match = _H1_RE.search(article_html)
            title = _TAG_RE.sub("", title_match.group(1)).strip() if title_match else f"article-{i}"
            body = _TAG_RE.sub("", article_html).strip()

            doc_ids.append(f"{file_path}#article-{i}")
            texts.append(f"{title}\n\n{body}")
            metas.append(self._encode_meta({"parser": self.name, "title": title, "index": i}))

        if not doc_ids:
            return pl.DataFrame(schema=self.OUTPUT_SCHEMA)

        return pl.DataFrame(
            {"doc_id": doc_ids, "raw_text": texts, "metadata": metas},
            schema=self.OUTPUT_SCHEMA,
        )


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-byop-"))
    src = work / "src"
    src.mkdir()

    (src / "policies.html").write_text(
        """
<html><body>
  <article id="a1">
    <h1>Article 1: Refund policy</h1>
    <p>Customers may request a refund within 30 days of purchase.</p>
  </article>
  <article id="a2">
    <h1>Article 2: Shipping</h1>
    <p>Standard shipping takes 3-5 business days.</p>
  </article>
  <article id="a3">
    <h1>Article 3: Privacy</h1>
    <p>We do not sell personal data to third parties.</p>
  </article>
</body></html>
""",
        encoding="utf-8",
    )

    sink = InMemorySink()
    pipeline = (
        RAGPipeline(storage_uri=f"file://{(work / 'lake').as_posix()}")
        .with_parser(HtmlArticleParser())
        .with_processor(PolarsProcessor(chunk_size=256, chunk_overlap=16))
        .with_embedder(HashEmbedder(dim=32))
        .with_sink(sink)
    )

    print(pipeline.run_incremental_sync(source=str(src)))
    print(f"\nIngested {len(sink)} chunks (one per HTML article).")

    [q] = HashEmbedder(dim=32).embed_batch(["how do refunds work?"])
    print("\nTop hits:")
    print(sink.search(q, k=3))

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
