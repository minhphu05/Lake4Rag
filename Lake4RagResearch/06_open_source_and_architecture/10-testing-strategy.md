# Testing Strategy for Lake4Rag

> **Verdict:** Lake4Rag's test pyramid is **pytest at the runner**,
> **Hypothesis for property-based invariants** (chunking, idempotent
> upsert), **moto for S3**, and **testcontainers for real Postgres /
> Milvus / MinIO** in CI. We target **85% line + 80% branch coverage
> on `src/lake4rag/`**, but the real quality bar is *"every public BYOP
> contract is exercised by an integration test against the real
> service in CI."* Mocks lie; real services don't.

---

## 1. The Testing Pyramid for a RAG Data Library

```
                       ┌─────────────────────────┐
                       │  E2E pipeline tests     │  ~5 tests
                       │  (Bronze→Silver→Gold→VDB)│  ~30 s/run
                       └─────────────────────────┘
                  ┌─────────────────────────────────────┐
                  │  Integration tests (testcontainers) │  ~50 tests
                  │  Real Postgres/pgvector, Qdrant,    │  ~3-5 min/run
                  │  MinIO, with the real Sink API      │
                  └─────────────────────────────────────┘
            ┌────────────────────────────────────────────────┐
            │  Unit tests + property tests (Hypothesis)      │  ~500 tests
            │  Pure-function chunking, schema validation,    │  <30 s/run
            │  CDF apply logic, config parsing, etc.         │
            └────────────────────────────────────────────────┘
```

**Rule of thumb:** if you're tempted to mock a Sink, write an
integration test against the real service instead. RAG bugs hide in
the boundary (vector dimension mismatch, distance metric mismatch,
authentication, batch size limits) — and mocks paper over exactly
those bugs.

> Source: [Testcontainers pattern for PostgreSQL integration tests](https://www.commontrace.org/trace/testcontainers-pattern-for-postgresql-integration-tests/),
> [How to Write Integration Tests with Testcontainers — OneUptime (2026)](https://oneuptime.com/blog/post/2026-02-20-integration-testing-testcontainers/view).

---

## 2. The Toolchain — One Block

```toml
# pyproject.toml — [dependency-groups]
dev = [
    # core runner
    "pytest>=8.2",
    "pytest-asyncio>=0.23",        # async Embedders, Sinks
    "pytest-cov>=5.0",             # coverage
    "pytest-benchmark>=4.0",       # perf regressions
    "pytest-xdist>=3.6",           # parallel test execution
    "pytest-timeout>=2.3",         # kill hung tests in CI

    # property-based
    "hypothesis>=6.100",

    # mocks for cloud services
    "moto[s3]>=5.0",               # S3 mock
    "responses>=0.25",             # requests/httpx HTTP mocks

    # real services in CI
    "testcontainers[postgres]>=4.7",
    "testcontainers[minio]>=4.7",
    "testcontainers-qdrant>=0.1",  # community plugin

    # snapshots
    "syrupy>=4.6",                 # Polars-DF snapshot testing
]
```

---

## 3. Project Test Layout

```
tests/
├── conftest.py                          # global fixtures (event_loop, …)
├── unit/                                # fast, no I/O, no Docker
│   ├── chunkers/
│   │   ├── test_recursive.py
│   │   ├── test_sentence.py
│   │   └── test_chunker_props.py        # Hypothesis property tests
│   ├── parsers/
│   │   ├── test_html.py
│   │   └── test_markdown.py
│   ├── embedders/
│   │   └── test_openai_mock.py          # responses-mocked HTTP
│   ├── sinks/
│   │   └── test_apply_cdf.py            # CDF dispatch logic
│   └── storage/
│       └── test_schema_validation.py
├── integration/                         # spins up real services via testcontainers
│   ├── conftest.py                      # session-scoped containers
│   ├── sinks/
│   │   ├── test_pgvector_sink.py
│   │   ├── test_qdrant_sink.py
│   │   └── test_milvus_sink.py
│   └── storage/
│       └── test_minio_delta.py
├── e2e/                                 # full Bronze→Gold→VDB pipelines
│   └── test_pdf_to_pgvector.py
├── perf/                                # pytest-benchmark
│   └── test_chunker_bench.py
└── data/                                # tiny PDF/HTML/MD fixtures
    ├── sample.pdf
    ├── sample.html
    └── sample.md
```

`unit/` runs in <30 s on every PR. `integration/` runs in <5 min in CI
under a Docker-enabled job. `e2e/` runs in <30 s with a pre-warmed
testcontainer set. `perf/` runs nightly and posts a comment on regressions.

---

## 4. `pytest.ini` / `pyproject.toml` Configuration

```toml
[tool.pytest.ini_options]
minversion       = "8.0"
addopts          = [
    "-ra",                          # show short summary for non-passing
    "--strict-markers",             # typo-protect markers
    "--strict-config",              # typo-protect ini keys
    "--tb=short",
    "-p no:cacheprovider",          # cleaner CI logs
]
testpaths        = ["tests"]
asyncio_mode     = "auto"           # @pytest.mark.asyncio implicit on `async def`
xfail_strict     = true
filterwarnings   = [
    "error",                        # warnings are errors in CI
    "ignore::DeprecationWarning:pkg_resources",
]
markers = [
    "integration:  spins up real services via testcontainers",
    "e2e:          full pipeline test (slow, Docker required)",
    "slow:         takes > 1 s",
    "perf:         performance regression test",
]
timeout            = 60                                   # kill hung tests
log_cli            = true
log_cli_level      = "INFO"
log_cli_format     = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
```

---

## 5. Async Fixture Discipline (the #1 source of flake)

Async tests against an async engine are the single biggest source of
flake in modern Python projects: an event loop and a fixture-scope
mismatch produces `RuntimeError: Event loop is closed` failures that
appear and disappear seemingly at random.

The cure is to align loop scope with fixture scope, **explicitly**:

```python
# tests/conftest.py
import pytest
import pytest_asyncio


@pytest.fixture(scope="session")
def event_loop_policy():
    """Use the default policy but force a single session-scoped loop."""
    import asyncio
    return asyncio.DefaultEventLoopPolicy()


@pytest_asyncio.fixture(loop_scope="session", scope="session")
async def http_client():
    """Reuse one httpx.AsyncClient across the whole session."""
    import httpx
    async with httpx.AsyncClient(timeout=10) as c:
        yield c
```

Rule: **engine = session, session = function**. Engines (HTTP clients,
DB pools, vector store clients) are session-scoped because they're
expensive to create. Per-test "sessions" (a transaction, a tmp prefix
inside a vector collection) are function-scoped so each test starts
clean.

> Source: [Pytest + Async SQLAlchemy: how to test async DB code without flaky sessions (2026)](https://medium.com/@babaian2001dan/pytest-async-sqlalchemy-how-to-test-async-db-code-without-flaky-sessions-af3f77661f93).

---

## 6. Mocking S3 with `moto`

For local-fast tests we don't want to spin up MinIO. `moto` patches
`boto3` to talk to an in-process fake S3.

```python
# tests/unit/storage/test_s3_ingestor.py
import boto3
import pytest
from moto import mock_aws

from lake4rag.ingestors.s3 import S3Ingestor


@pytest.fixture
def s3_bucket():
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="lake4rag-test")
        s3.put_object(Bucket="lake4rag-test", Key="docs/a.pdf", Body=b"%PDF-fake")
        s3.put_object(Bucket="lake4rag-test", Key="docs/b.html", Body=b"<html>x</html>")
        yield "lake4rag-test"


def test_s3_ingestor_lists_only_supported_extensions(s3_bucket):
    ing = S3Ingestor(bucket=s3_bucket, prefix="docs/", extensions=[".pdf", ".html"])
    keys = sorted(d.key for d in ing.discover())
    assert keys == ["docs/a.pdf", "docs/b.html"]
```

`moto` is **fast** (~10 ms / test) but doesn't catch real-AWS quirks
(throttling, eventual consistency on `LIST`, …). For those we add a
small `integration/storage/test_minio_delta.py` that uses MinIO via
testcontainers.

---

## 7. Real Postgres / pgvector via Testcontainers

The `pgvector` Sink is the canonical example. We test the *real* extension,
the real distance functions, the real ANN index — because that's where
RAG bugs live.

```python
# tests/integration/sinks/test_pgvector_sink.py
from __future__ import annotations

import pytest
import polars as pl
from testcontainers.postgres import PostgresContainer

from lake4rag.sinks.pgvector import PgVectorSink, PgVectorConfig


# ---- session-scoped container -- starts ONCE for the whole test session --
@pytest.fixture(scope="session")
def pg_container():
    with PostgresContainer("pgvector/pgvector:pg16") as c:
        yield c


@pytest.fixture(scope="session")
def pg_dsn(pg_container):
    return pg_container.get_connection_url().replace(
        "postgresql+psycopg2://",  # testcontainers default scheme
        "postgresql://",
    )


# ---- function-scoped clean schema -- each test starts fresh -------------
@pytest.fixture
def pg_clean_schema(pg_dsn):
    import psycopg
    schema = "test_lake4rag"
    with psycopg.connect(pg_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        cur.execute(f"CREATE SCHEMA {schema}")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    yield schema


# ---- the actual test ----------------------------------------------------
def test_pgvector_upsert_then_delete_roundtrip(pg_dsn, pg_clean_schema):
    sink = PgVectorSink(
        PgVectorConfig(
            name="test",
            dsn=pg_dsn,
            schema=pg_clean_schema,
            table="chunks",
            embedding_dim=4,
            distance="cosine",
        )
    )
    sink.create_or_migrate()

    rows = pl.DataFrame({
        "chunk_id":        ["a", "b", "c"],
        "parent_doc_id":   ["d1", "d1", "d2"],
        "text":            ["x", "y", "z"],
        "embedding":       [[0.1, 0.2, 0.3, 0.4]] * 3,
        "embedding_model": ["openai:text-embedding-3-small"] * 3,
    })

    s1 = sink.upsert(rows)
    assert s1.inserted == 3 and s1.updated == 0

    # second upsert with the same chunk_ids ⇒ all updates
    s2 = sink.upsert(rows.with_columns(pl.lit("zz").alias("text")))
    assert s2.inserted == 0 and s2.updated == 3

    s3 = sink.delete(["a", "b"])
    assert s3.deleted == 2

    remaining = sink.fetch_by_ids(["a", "b", "c"])
    assert remaining.height == 1 and remaining["chunk_id"][0] == "c"
```

**Why session-scoped containers?** Starting Postgres takes ~3 s. If we
made it function-scoped, our 50 integration tests would take 2.5 min
just on container startup. Session-scoping pulls that to ~3 s total,
and the per-test `DROP SCHEMA / CREATE SCHEMA` gives us isolation in
~10 ms per test.

> Source: [Testcontainers pattern for PostgreSQL — CommonTrace](https://www.commontrace.org/trace/testcontainers-pattern-for-postgresql-integration-tests/).

---

## 8. Property-Based Tests for Chunking

Chunkers are *the* place where invariants matter and bugs hide. Use
Hypothesis:

```python
# tests/unit/chunkers/test_chunker_props.py
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck

from lake4rag.chunkers.recursive import RecursiveChunker, RecursiveChunkerConfig

cfg = RecursiveChunkerConfig(chunk_size=400, chunk_overlap=80)
chunker = RecursiveChunker(cfg)


# ---- invariant 1: no chunk exceeds the configured size limit ------------
@given(text=st.text(min_size=0, max_size=20_000))
@settings(max_examples=200, deadline=2_000, suppress_health_check=[HealthCheck.too_slow])
def test_no_chunk_exceeds_chunk_size(text: str) -> None:
    chunks = chunker.split(text)
    assert all(len(c.text) <= cfg.chunk_size for c in chunks), (
        f"max chunk = {max((len(c.text) for c in chunks), default=0)}"
    )


# ---- invariant 2: chunking is idempotent on already-chunked input -------
@given(text=st.text(min_size=0, max_size=cfg.chunk_size))
def test_short_text_yields_at_most_one_chunk(text: str) -> None:
    chunks = chunker.split(text)
    assert len(chunks) <= 1


# ---- invariant 3: concatenated chunks cover all input characters --------
@given(text=st.text(min_size=1, max_size=20_000).filter(lambda s: s.strip()))
def test_chunks_cover_all_non_whitespace_chars(text: str) -> None:
    chunks = chunker.split(text)
    joined = "".join(c.text for c in chunks)
    # account for chunk_overlap: every char appears at least once
    for ch in set(text) - set(" \t\n\r"):
        assert ch in joined


# ---- invariant 4: chunk_id is stable for the same input -----------------
@given(text=st.text(min_size=100, max_size=1_000))
def test_chunk_ids_are_deterministic(text: str) -> None:
    a = [c.chunk_id for c in chunker.split(text)]
    b = [c.chunk_id for c in chunker.split(text)]
    assert a == b
```

Hypothesis will *find* the regex backtracking case, the empty-string
case, the only-newlines case, the unicode-edge case — automatically.

---

## 9. Snapshot Testing Polars DataFrames with `syrupy`

For chunker outputs, parser outputs, and config-resolution results,
snapshot tests are easier to maintain than 30-line `assert_frame_equal`
calls.

```python
# tests/unit/parsers/test_markdown.py
import polars as pl
from lake4rag.parsers.md import MarkdownParser


def test_markdown_parser_snapshot(snapshot):
    parser = MarkdownParser()
    df: pl.DataFrame = parser.parse_path("tests/data/sample.md")

    assert df.to_dicts() == snapshot     # ← syrupy compares vs __snapshots__/
```

First run: `pytest --snapshot-update`. Subsequent runs: drift triggers a
diff. Snapshot files live next to the test in `__snapshots__/`.

---

## 10. Performance Regression with `pytest-benchmark`

Performance is a feature for Lake4Rag (Polars+Rust theme). Track it.

```python
# tests/perf/test_chunker_bench.py
import pytest
from lake4rag.chunkers.recursive import RecursiveChunker, RecursiveChunkerConfig

with open("tests/data/lorem_100k.txt") as f:
    LARGE = f.read()


def test_recursive_chunker_throughput(benchmark):
    chunker = RecursiveChunker(RecursiveChunkerConfig(chunk_size=400, chunk_overlap=80))
    chunks = benchmark(chunker.split, LARGE)
    assert len(chunks) > 100
```

Run with:

```bash
uv run pytest tests/perf/ --benchmark-only --benchmark-autosave
```

CI nightly job compares to the saved baseline; >10% regression posts a
PR comment. Use the GitHub Action
`benchmark-action/github-action-benchmark` to automate this.

---

## 11. Coverage — Targets and Configuration

```toml
[tool.coverage.run]
source       = ["src/lake4rag"]
branch       = true
parallel     = true        # combine results from pytest-xdist workers
omit         = [
    "src/lake4rag/_typing.py",
    "src/lake4rag/cli/__main__.py",   # tested via subprocess in e2e
]

[tool.coverage.report]
fail_under   = 85
show_missing = true
skip_covered = true
exclude_lines = [
    "pragma: no cover",
    "raise NotImplementedError",
    "if TYPE_CHECKING:",
    "if __name__ == .__main__.:",
    "@(abc\\.)?abstractmethod",
]
```

Run: `uv run pytest --cov --cov-branch --cov-report=term-missing
--cov-report=xml`. Upload `coverage.xml` to Codecov:

```yaml
- name: Upload coverage to Codecov
  uses: codecov/codecov-action@v4
  with:
    files: coverage.xml
    fail_ci_if_error: true
    token: ${{ secrets.CODECOV_TOKEN }}
```

Coverage targets we enforce:

| Layer                | Line coverage | Branch coverage |
| -------------------- | ------------- | --------------- |
| `src/lake4rag/core/` | 95%           | 90%             |
| Parsers              | 85%           | 75%             |
| Embedders            | 85%           | 75%             |
| Sinks                | 85%           | 75%             |
| Overall              | **85%**       | **80%**         |

Don't fetishize coverage. A test that hits a line without asserting
anything meaningful is worthless. Track coverage but argue about
*invariants*.

---

## 12. End-to-End Pipeline Test

The "definition of done" for a release: this test must pass.

```python
# tests/e2e/test_pdf_to_pgvector.py
import pytest
import polars as pl
import psycopg

from lake4rag.pipeline import Pipeline


@pytest.mark.e2e
def test_pdf_to_pgvector_end_to_end(tmp_path, pg_dsn, pg_clean_schema, fake_openai):
    pipeline = Pipeline.from_yaml("tests/e2e/configs/pdf_to_pgvector.yaml") \
        .with_overrides({
            "storage.root":  str(tmp_path),
            "sink.dsn":      pg_dsn,
            "sink.schema":   pg_clean_schema,
        })

    result = pipeline.run(input_path="tests/data/sample.pdf")
    assert result.docs_ingested == 1
    assert result.chunks_produced > 5
    assert result.embeddings_synced == result.chunks_produced

    # verify the row landed in pgvector
    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {pg_clean_schema}.chunks")
        (n,) = cur.fetchone()
    assert n == result.chunks_produced
```

`fake_openai` is a session-scoped fixture that uses `responses` to
intercept HTTPS calls and return deterministic embeddings — we don't
spend money in CI.

---

## 13. CI Test Job (excerpt)

```yaml
# .github/workflows/test.yml
jobs:
  unit:
    strategy:
      fail-fast: false
      matrix:
        python: ["3.10", "3.11", "3.12", "3.13"]
        os:     [ubuntu-latest, macos-latest, windows-latest]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
        with: { python-version: ${{ matrix.python }}, enable-cache: true }
      - run: uv sync --frozen --all-extras --group dev
      - run: uv run pytest tests/unit -n auto --cov --cov-report=xml
      - uses: codecov/codecov-action@v4
        with: { files: coverage.xml, token: ${{ secrets.CODECOV_TOKEN }} }

  integration:
    runs-on: ubuntu-latest        # Docker requires Linux
    services: { docker: { image: docker:dind } }
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync --frozen --all-extras --group dev
      - run: uv run pytest tests/integration -m integration --timeout=300

  e2e:
    needs: integration
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync --frozen --all-extras --group dev
      - run: uv run pytest tests/e2e -m e2e --timeout=600
```

---

## 14. Tactical Patterns We Recommend

- **Never share state between tests via class attributes or module
  globals.** Use fixtures.
- **Prefer factories over fixtures** for *data*. A factory function
  is parameterizable; a fixture isn't (well, easily).
- **Tag every slow test.** Mark with `@pytest.mark.slow`; allow `pytest -m "not slow"`
  for the inner-loop dev experience.
- **Don't catch exceptions in tests** unless asserting on them
  (`pytest.raises(...)`). Catching makes a flaky test green.
- **Record-and-replay HTTP cassettes** with `vcrpy` when you must talk
  to an external API (rare — most of ours are sinks/embedders we mock).
- **Snapshot the *schema*, not the bytes**, of Polars DataFrames where
  possible. Bytes change with library upgrades; schemas don't.

---

## 15. References

- pytest docs — [Configuration / pyproject.toml](https://docs.pytest.org/en/stable/reference/customize.html)
- pytest-asyncio docs — [Async tests](https://pytest-asyncio.readthedocs.io/)
- Hypothesis — [Quick start](https://hypothesis.readthedocs.io/en/latest/quickstart.html)
- moto — [Getting Started](https://docs.getmoto.org/en/latest/docs/getting_started.html)
- testcontainers-python — [Docs](https://testcontainers-python.readthedocs.io/)
- syrupy — [Snapshot testing for pytest](https://github.com/syrupy-project/syrupy)
- pytest-benchmark — [docs](https://pytest-benchmark.readthedocs.io/)
- OneUptime — [Integration Testing with Testcontainers (2026)](https://oneuptime.com/blog/post/2026-02-20-integration-testing-testcontainers/view)
- Medium / Babaian Daniel — [Pytest + Async SQLAlchemy without flaky sessions (2026)](https://medium.com/@babaian2001dan/pytest-async-sqlalchemy-how-to-test-async-db-code-without-flaky-sessions-af3f77661f93)

---

## 16. Lake4Rag Action Items

1. Stand up `tests/unit/`, `tests/integration/`, `tests/e2e/` from
   day 1 — the layout signals intent to contributors.
2. Pin `asyncio_mode = "auto"` and document the
   "engine=session, transaction=function" rule in
   `CONTRIBUTING.md` to head off async flake.
3. Bake testcontainers into the integration job for **every** Sink we
   ship. No mock-only Sink ever lands.
4. Add `pytest-benchmark` nightly job with autosave so we can spot
   Polars / delta-rs regressions across releases.
5. Enforce `--cov-fail-under=85` in CI from week 1 — easier to keep a
   bar than to claw back to one.
