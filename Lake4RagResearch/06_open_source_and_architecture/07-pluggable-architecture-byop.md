# BYOP — Bring Your Own Parser / Embedder / Sink (Pluggable Architecture)

> **Verdict:** Lake4Rag is a **framework**, not a kitchen sink. We provide
> a tight set of high-quality built-ins and lean on Python's
> `entry_points` + Abstract Base Classes to let third-party packages add
> Parsers, Embedders, Sinks, and Storage without forking us. This is the
> Open/Closed Principle, applied — and it's what made Airflow, pytest,
> and LangChain ecosystems explode.

---

## 1. The SOLID Principle in One Sentence

> *Open for extension, closed for modification.*
> — Bertrand Meyer's **Open/Closed Principle**

A library is **closed** to source-level changes (no monkey-patching, no
forks) but **open** to behavioral extension (drop-in plugins). The two
mechanisms Python gives us:

1. **Abstract Base Classes (`abc.ABC`)** for compile-time-ish contract.
2. **`entry_points` plugin discovery** for runtime ecosystem growth.

Together they let Lake4Rag say: *"Here is the contract; if your code
satisfies it, you're a first-class citizen."*

---

## 2. The Big Four Plugin Surfaces

| Surface         | Base class            | Entry-point group         | Examples (built-in)         | Examples (3rd-party)               |
| --------------- | --------------------- | ------------------------- | --------------------------- | ---------------------------------- |
| **Parser**      | `BaseParser`          | `lake4rag.parsers`        | PDF, HTML, DOCX, Markdown   | `lake4rag-confluence`, `lake4rag-notion` |
| **Chunker**     | `BaseChunker`         | `lake4rag.chunkers`       | recursive, sentence, header | `lake4rag-semantic-chunker`        |
| **Embedder**    | `BaseEmbedder`        | `lake4rag.embedders`      | OpenAI, Voyage, local ST    | `lake4rag-cohere`, `lake4rag-bedrock` |
| **Sink**        | `BaseSink`            | `lake4rag.sinks`          | pgvector, Qdrant, Milvus    | `lake4rag-weaviate`, `lake4rag-chroma` |
| **Storage**     | `BaseStorage`         | `lake4rag.storage`        | Delta Lake                  | `lake4rag-iceberg`, `lake4rag-hudi` |
| **Ingestor**    | `BaseIngestor`        | `lake4rag.ingestors`      | filesystem, S3              | `lake4rag-kafka`, `lake4rag-rss`   |

Each surface is a **separate** entry-point group so a user can adopt
Lake4Rag for *just* the part they need.

---

## 3. Defining a Contract — `BaseSink` Walkthrough

```python
# src/lake4rag/sinks/base.py
"""Sink contract — push Gold-table embeddings to a vector store."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import polars as pl
from pydantic import BaseModel


class SinkConfig(BaseModel):
    """Common config every Sink accepts. Subclasses extend this."""

    name: str                                # logical name in pipeline.yaml
    embedding_model: str                     # which Gold rows to push
    batch_size: int = 1000


@dataclass
class UpsertStats:
    inserted: int = 0
    updated:  int = 0
    deleted:  int = 0
    failed:   int = 0


class BaseSink(ABC):
    """Push embeddings + metadata to a vector store.

    Implementors must support:
      - upsert(): write or replace rows by chunk_id
      - delete(): remove rows by chunk_id
      - The lifecycle hooks: open(), close(), health()
    """

    config_class: type[SinkConfig] = SinkConfig

    def __init__(self, config: Mapping | SinkConfig) -> None:
        if isinstance(config, Mapping):
            config = self.config_class(**config)
        self.config: SinkConfig = config
        self._opened = False

    # --- lifecycle -------------------------------------------------------------
    def open(self) -> None:
        """Acquire connection / pool. Idempotent. Default: no-op."""
        self._opened = True

    def close(self) -> None:
        """Release resources. Idempotent."""
        self._opened = False

    @abstractmethod
    def health(self) -> bool:
        """Return True if the sink is reachable and accepting writes."""

    # --- core operations -------------------------------------------------------
    @abstractmethod
    def upsert(self, batch: pl.DataFrame) -> UpsertStats:
        """Insert or update rows keyed by chunk_id.

        Required columns:
          chunk_id   : Utf8
          embedding  : List(Float32)
          text       : Utf8
          metadata   : Struct (or Utf8 JSON)
        """

    @abstractmethod
    def delete(self, chunk_ids: Sequence[str]) -> UpsertStats:
        """Hard-delete rows by chunk_id."""

    # --- optional, with sensible defaults --------------------------------------
    def upsert_iter(self, batches: Iterable[pl.DataFrame]) -> UpsertStats:
        """Convenience: stream batches and aggregate stats."""
        total = UpsertStats()
        for b in batches:
            s = self.upsert(b)
            total.inserted += s.inserted
            total.updated  += s.updated
            total.failed   += s.failed
        return total

    def __enter__(self) -> "BaseSink":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
```

The contract is:
- **One mandatory class** (`BaseSink`).
- **Two mandatory methods** (`upsert`, `delete`, `health`).
- **A typed config schema** via Pydantic for validation + auto-docs.
- **Lifecycle hooks** that default to no-op — implementors override only
  what they need.

This is **the same pattern Pytest uses for plugins, Airflow uses for
operators, and Hugging Face uses for `Tokenizer`/`Model`.**

---

## 4. Implementing a Plugin — `lake4rag-weaviate` (3rd-party)

A community member wants to add Weaviate support without committing to
Lake4Rag core. They publish a separate PyPI package.

### Their `pyproject.toml`

```toml
[project]
name = "lake4rag-weaviate"
version = "0.1.0"
description = "Weaviate sink for Lake4Rag"
requires-python = ">=3.10"
dependencies = [
    "lake4rag>=0.2",
    "weaviate-client>=4.5",
]

# THIS is the magic — registers a Lake4Rag plugin.
[project.entry-points."lake4rag.sinks"]
weaviate = "lake4rag_weaviate.sink:WeaviateSink"
```

### Their `lake4rag_weaviate/sink.py`

```python
from __future__ import annotations
import polars as pl
import weaviate
from pydantic import Field
from lake4rag.sinks.base import BaseSink, SinkConfig, UpsertStats


class WeaviateSinkConfig(SinkConfig):
    url: str = Field(..., description="Weaviate cluster URL")
    api_key: str | None = None
    class_name: str = "Lake4RagChunk"


class WeaviateSink(BaseSink):
    config_class = WeaviateSinkConfig
    config: WeaviateSinkConfig

    def open(self) -> None:
        super().open()
        auth = weaviate.AuthApiKey(self.config.api_key) if self.config.api_key else None
        self._client = weaviate.connect_to_wcs(self.config.url, auth_credentials=auth)

    def close(self) -> None:
        if self._opened:
            self._client.close()
        super().close()

    def health(self) -> bool:
        return self._client.is_ready()

    def upsert(self, batch: pl.DataFrame) -> UpsertStats:
        stats = UpsertStats()
        coll = self._client.collections.get(self.config.class_name)
        with coll.batch.dynamic() as batcher:
            for row in batch.iter_rows(named=True):
                batcher.add_object(
                    properties={"text": row["text"], **row.get("metadata", {})},
                    vector=row["embedding"],
                    uuid=row["chunk_id"],
                )
                stats.inserted += 1
        return stats

    def delete(self, chunk_ids):
        coll = self._client.collections.get(self.config.class_name)
        for cid in chunk_ids:
            coll.data.delete_by_id(cid)
        return UpsertStats(deleted=len(chunk_ids))
```

### A user installs both and wires it up

```bash
pip install lake4rag lake4rag-weaviate
```

```yaml
# pipeline.yaml
sinks:
  - name: prod
    type: weaviate                           # discovered via entry_points
    url: https://my-cluster.weaviate.network
    api_key_env: WEAVIATE_API_KEY
    embedding_model: text-embedding-3-large
```

**No code change to Lake4Rag.** That is the OCP, satisfied.

---

## 5. The Discovery Mechanism

Lake4Rag's plugin registry is ~25 lines of code:

```python
# src/lake4rag/plugins.py
"""Plugin discovery via standard library importlib.metadata."""
from __future__ import annotations
from functools import lru_cache
from importlib.metadata import entry_points, EntryPoint
from typing import Type

from lake4rag.sinks.base import BaseSink

GROUP_PARSERS   = "lake4rag.parsers"
GROUP_CHUNKERS  = "lake4rag.chunkers"
GROUP_EMBEDDERS = "lake4rag.embedders"
GROUP_SINKS     = "lake4rag.sinks"
GROUP_STORAGE   = "lake4rag.storage"
GROUP_INGESTORS = "lake4rag.ingestors"


@lru_cache(maxsize=None)
def _discover(group: str) -> dict[str, EntryPoint]:
    """Return {name -> EntryPoint} for a plugin group."""
    return {ep.name: ep for ep in entry_points(group=group)}


def list_sinks() -> list[str]:
    return sorted(_discover(GROUP_SINKS).keys())


def get_sink_class(name: str) -> Type[BaseSink]:
    eps = _discover(GROUP_SINKS)
    if name not in eps:
        raise ValueError(
            f"Unknown sink {name!r}. Installed sinks: {list_sinks()}.\n"
            f"Did you forget to `pip install lake4rag-{name}`?"
        )
    cls = eps[name].load()
    if not issubclass(cls, BaseSink):
        raise TypeError(f"{cls!r} is registered as a sink but does not subclass BaseSink")
    return cls


def make_sink(name: str, config: dict) -> BaseSink:
    return get_sink_class(name)(config)
```

Calling `entry_points(group="lake4rag.sinks")` is a Python 3.10+ standard
library call — no extra dependencies. Discovery happens at first
invocation, cached for the process lifetime.

> Source: <https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/>
> Source: <https://packaging.python.org/specifications/entry-points/>

---

## 6. Examples in the Wild — Patterns Lake4Rag Mirrors

### Apache Airflow — Operators

```python
[project.entry-points."airflow.providers"]
postgres = "airflow.providers.postgres.get_provider_info:get_provider_info"
```

Airflow's entire provider ecosystem (~100+ packages, AWS/GCP/Snowflake/etc.)
is entry-point discovery. The `airflow` core package stays small; functionality
is opt-in via `pip install apache-airflow-providers-postgres`.

### Pytest — Plugins & Fixtures

```python
[project.entry-points.pytest11]
hypothesis = "_hypothesis_pytestplugin"
```

Every pytest plugin (`pytest-asyncio`, `pytest-cov`, `pytest-benchmark`,
`pytest-mock`, …) registers under the `pytest11` group. Pytest core has
no idea Hypothesis exists; it just loads anyone in the group at startup.

### Django — Apps & Backends

Django's database backends and storage backends are dotted-path-loaded, not
entry-points, but the contract is the same: a base class
(`BaseDatabaseWrapper`, `Storage`) and a registry.

### LangChain — Integrations

LangChain's `langchain-community` package and the dozens of
`langchain-<provider>` packages (`langchain-openai`,
`langchain-anthropic`, `langchain-postgres`, …) follow exactly this
pattern. The core stays opinionated; extensions ship separately.

> Source (Airflow providers) — <https://airflow.apache.org/docs/apache-airflow-providers/>
> Source (Pytest plugins) — <https://docs.pytest.org/en/stable/how-to/writing_plugins.html>

---

## 7. Discovery API Lake4Rag Exposes

```python
import lake4rag

# What's installed?
lake4rag.list_parsers()
# ['html', 'pdf', 'markdown']

lake4rag.list_sinks()
# ['inmemory', 'pgvector', 'qdrant', 'weaviate']     # weaviate added by 3rd party

# Construct from name
sink = lake4rag.make_sink("weaviate", {"url": "...", "embedding_model": "..."})

# Conformance test (built-in regression suite for plugin authors)
from lake4rag.testing import sink_conformance
sink_conformance(sink)   # raises if the contract is violated
```

The CLI exposes the same:

```bash
lake4rag plugins list
# Parsers : html, pdf, markdown
# Sinks   : inmemory, pgvector, qdrant, weaviate (lake4rag-weaviate==0.1.0)

lake4rag sink test weaviate --config configs/weaviate.yaml
# Running conformance suite for WeaviateSink ... 23/23 passed.
```

---

## 8. Versioning the Plugin Contract

A plugin contract change can break ecosystem packages. Lake4Rag uses a
**`PROTOCOL_VERSION`** class attribute and a `__lake4rag_protocol__` PyPI
trove classifier so users get clear errors:

```python
class BaseSink(ABC):
    PROTOCOL_VERSION = 1   # bump on breaking change
```

```python
# Loader checks compatibility
if loaded_cls.PROTOCOL_VERSION not in COMPATIBLE_PROTOCOLS:
    raise IncompatiblePluginError(
        f"Sink {name!r} (protocol v{loaded_cls.PROTOCOL_VERSION}) is "
        f"incompatible with Lake4Rag {lake4rag.__version__} "
        f"(supports v{sorted(COMPATIBLE_PROTOCOLS)})."
    )
```

Bumping `PROTOCOL_VERSION` is a major version bump for Lake4Rag and a
deprecation cycle. We follow the same model as the Apache Arrow Flight
protocol versioning.

---

## 9. Conformance Suite — `lake4rag.testing`

The single most underrated practice from successful plugin ecosystems
(Pytest, Airflow, LangChain) is providing a **reusable test suite** that
plugin authors run against their implementation:

```python
# src/lake4rag/testing/conformance.py
"""Reusable test suite plugin authors run against their sink."""
import pytest
import polars as pl

from lake4rag.sinks.base import BaseSink


def sink_conformance(sink: BaseSink) -> None:
    """Run the full conformance suite. Raises pytest.fail on violation."""
    with sink:
        assert sink.health()
        _test_upsert_then_read(sink)
        _test_idempotent_upsert(sink)
        _test_delete(sink)
        _test_unicode_safety(sink)
        _test_large_batch(sink, n=10_000)
```

Plugin authors then just write:

```python
# tests/test_my_sink.py
from lake4rag.testing import sink_conformance
from lake4rag_weaviate import WeaviateSink

def test_conformance(weaviate_container):
    sink = WeaviateSink({"url": weaviate_container.url, "embedding_model": "test"})
    sink_conformance(sink)   # done.
```

This guarantees ecosystem quality without us reviewing every PR in every
plugin repo.

---

## 10. The "Built-In vs Third-Party" Decision Tree

When deciding whether a Parser/Embedder/Sink belongs **inside** Lake4Rag:

| Question                                                   | Built-in    | Third-party plugin |
| ---------------------------------------------------------- | ----------- | ------------------ |
| Is it part of the >= 80% common case?                      | ✅ yes      | ❌ no              |
| Does it have a heavy native dep? (PyMuPDF, faiss-gpu)      | ❌ extra    | ✅ separate package |
| Does it require a paid SaaS account at minimum?            | ❌          | ✅                 |
| Is it AGPL/SSPL/etc. license?                              | ❌          | ✅ (or as opt-in extra) |
| Is it experimental (< 6 months production validation)?     | ❌          | ✅                 |
| Would it bloat the core install? (add >50MB to wheels)     | ❌          | ✅                 |

**Default verdict:** built-in stays small. Anything with friction goes
third-party. Lake4Rag rewards the ecosystem with discoverability — we
publish a `awesome-lake4rag` README listing community plugins.

---

## 11. Pros and Cons of BYOP

### Pros

- **Explosive ecosystem growth.** Anyone can add a backend without core
  approval. (See: Airflow has 1,500+ providers.)
- **Slim core install.** `pip install lake4rag` is < 30 MB, not 5 GB.
- **License segregation.** AGPL/proprietary plugins live in user-controlled
  packages.
- **Clear contracts.** ABC + Pydantic schemas + conformance suite are
  self-documenting.
- **Easy upgrades.** Plugin authors choose when to support new core
  versions.

### Cons (and mitigations)

- **Discovery friction.** "How do I list installed sinks?" → CLI command.
- **Quality variance.** Anyone can publish a broken plugin → conformance
  suite + `awesome-` curated list + plugin badges (gold/silver/bronze).
- **Version-skew bugs.** Old plugin + new core → `PROTOCOL_VERSION` and
  clear errors.
- **Slower first-call.** Entry-point scanning ~50ms once → cached after.
- **Documentation fragmentation.** Use mkdocstrings to pull docs from
  installed plugins into the same site.

---

## 12. Sources

- *Open/Closed Principle* — Bertrand Meyer, *Object-Oriented Software
  Construction* (1988); restated by Robert C. Martin in SOLID.
- *Creating and discovering plugins* — Python Packaging User Guide
  <https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/>
- *Entry points specification* — PyPA
  <https://packaging.python.org/specifications/entry-points/>
- *importlib.metadata* — Python docs
  <https://docs.python.org/3/library/importlib.metadata.html>
- *setuptools entry_points* — setuptools docs
  <https://setuptools.pypa.io/en/latest/userguide/entry_point.html>
- *Apache Airflow providers* —
  <https://airflow.apache.org/docs/apache-airflow-providers/>
- *Writing pytest plugins* —
  <https://docs.pytest.org/en/stable/how-to/writing_plugins.html>
- *Django pluggable apps* —
  <https://docs.djangoproject.com/en/5.0/ref/applications/>
- *LangChain integrations* —
  <https://python.langchain.com/docs/integrations/providers/>
