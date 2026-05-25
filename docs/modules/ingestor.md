# Ingestor module

The **Ingestor** is the entry point of the pipeline. It only does **discovery** -- it walks a source (a folder, an S3 prefix, an API) and yields one `SourceItem` per document. The actual reading/decoding of bytes is delegated to the [Parser](parser.md).

This split keeps ingestors I/O-bound and trivially swappable -- a future Kafka or Event Hubs streaming ingestor will look just like the file-system one from the pipeline's point of view.

## The contract

```python
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

@dataclass(frozen=True)
class SourceItem:
    uri: str
    suggested_doc_id: str
    metadata: dict

class BaseIngestor(ABC):
    name: str = "base"
    @abstractmethod
    def discover(self, source: str) -> Iterable[SourceItem]: ...
```

That's it.

## Built-in: `FileSystemIngestor`

```python
from lake4rag.ingestor import FileSystemIngestor

ingestor = FileSystemIngestor(
    include=["*.pdf", "*.txt", "*.md"],
    exclude=["draft_*", "**/.*"],
    recursive=True,
)
```

| Parameter | Default | Notes |
|---|---|---|
| `include` | `("*.txt", "*.md", "*.pdf")` | Glob patterns matched against the file *name* (not full path). |
| `exclude` | `()` | Applied after `include`. |
| `recursive` | `True` | Walk subdirectories. |
| `follow_symlinks` | `False` | Stay safe by default. |

## Cloud sources via `fsspec`

If you point the ingestor at a non-`file://` URI, Lake4Rag transparently delegates discovery to [`fsspec`](https://filesystem-spec.readthedocs.io/):

```python
ingestor = FileSystemIngestor(include=["*.pdf"])
items = list(ingestor.discover("s3://my-bucket/legal/"))
```

You'll need `pip install fsspec s3fs` (or `adlfs`, `gcsfs`, ...) for this.

## Writing your own

A custom ingestor is just a class that yields `SourceItem`s. Example: a Web-API harvester.

```python
from collections.abc import Iterable
import requests
from lake4rag.ingestor import BaseIngestor, SourceItem

class CourtAPIIngestor(BaseIngestor):
    name = "court_api"

    def __init__(self, base_url: str, api_key: str):
        self._base = base_url.rstrip("/")
        self._key = api_key

    def discover(self, source: str) -> Iterable[SourceItem]:
        # `source` could be a date range, a court id, ... whatever you want.
        page = 1
        while True:
            r = requests.get(
                f"{self._base}/cases",
                params={"q": source, "page": page},
                headers={"Authorization": f"Bearer {self._key}"},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json()
            for c in data["items"]:
                yield SourceItem(
                    uri=c["pdf_url"],
                    suggested_doc_id=c["case_number"],
                    metadata={"court": c["court"], "year": c["year"]},
                )
            if not data.get("has_next"):
                break
            page += 1

pipeline.with_ingestor(CourtAPIIngestor(base_url=..., api_key=...))
```

The pipeline will then pass each `item.uri` to the configured Parser. As long as the parser knows how to handle that URI (e.g. an HTTP-aware PDF parser), you are done.

## Deduplication

You **don't** need to deduplicate inside your ingestor. Lake4Rag computes a `content_hash` over the parser's output and skips Bronze rows whose `(doc_id, content_hash)` pair already exists. So even if your crawler delivers the same case twice in a single batch, only one row lands in Bronze.

If your data source is huge and even *parsing* the duplicates is expensive, you can hash a cheap proxy (URL + last-modified header) inside `discover()` and skip clones early -- but it is an optimisation, not a correctness requirement.
