# Contributing to Lake4Rag

Thanks for your interest in making Lake4Rag better. This document explains how to set up a local dev environment, the conventions we follow, and how to ship a high-quality pull request.

By participating you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Table of contents

- [TL;DR for the impatient](#tldr-for-the-impatient)
- [Development setup](#development-setup)
- [Project layout](#project-layout)
- [Code style](#code-style)
- [Testing](#testing)
- [Writing a new Sink](#writing-a-new-sink)
- [Writing a new Parser](#writing-a-new-parser)
- [Writing a new Embedder](#writing-a-new-embedder)
- [Documentation](#documentation)
- [Commit messages & PR checklist](#commit-messages--pr-checklist)
- [Releases](#releases)
- [Reporting bugs / asking questions](#reporting-bugs--asking-questions)

---

## TL;DR for the impatient

```bash
git clone https://github.com/lake4rag/lake4rag.git
cd lake4rag

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,all,docs]"
pre-commit install

# Run the full test suite (fast unit tests only)
pytest -m "not integration"

# Lint + format
ruff check . --fix
ruff format .

# Build the docs locally
mkdocs serve
```

If `pytest` and `ruff` are green, you are good to open a PR.

---

## Development setup

### Prerequisites

| Tool | Version | Why |
|---|---|---|
| Python | 3.10+ | Type-hint syntax, `match`/`case`. |
| `pip` | 23+ | PEP 660 editable installs. |
| Git | any | Obvious. |
| Docker (optional) | any | For integration tests against pgvector / Qdrant / Mongo / Milvus. |

### Step-by-step

```bash
# 1. Fork & clone
git clone git@github.com:<your-handle>/lake4rag.git
cd lake4rag
git remote add upstream https://github.com/lake4rag/lake4rag.git

# 2. Create an isolated env (venv, conda, uv — your call)
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install in editable mode with dev + all extras
pip install --upgrade pip
pip install -e ".[dev,all,docs]"

# 4. Wire up pre-commit hooks (formatting, linting, license header)
pre-commit install
pre-commit run --all-files     # one-time sanity sweep

# 5. (Optional) bring up the integration-test stack
docker compose -f tests/docker/docker-compose.yml up -d
```

The integration-test stack starts a local Postgres+pgvector, Qdrant, MongoDB, and MinIO — enough to exercise every default Sink and the cloud-storage code paths without touching real cloud accounts.

---

## Project layout

```
lake4rag/
├── src/lake4rag/
│   ├── pipeline.py           # RAGPipeline orchestrator
│   ├── config.py             # Pydantic models for YAML / dict configs
│   ├── storage/              # DeltaLakeStorage, BaseStorage
│   ├── ingestor/             # FileSystemIngestor, hashing utils
│   ├── parsers/              # BaseParser + SimpleTextParser, FastPDFParser
│   ├── processors/           # PolarsProcessor + chunkers/
│   ├── embedder/             # BaseEmbedder + Voyage / OpenAI / Hash
│   ├── sinks/                # BaseSink + pgvector / mongo / qdrant / milvus / pinecone / in-memory
│   ├── cli.py                # `lake4rag run --config pipeline.yaml`
│   └── utils/                # logging, schemas, retry helpers
├── tests/
│   ├── unit/                 # Pure unit tests (pytest -m "not integration")
│   ├── integration/          # Need a sink running (pytest -m integration)
│   └── fixtures/             # Sample text / PDFs / parquet
├── docs/                     # MkDocs Material site
├── examples/                 # Runnable end-to-end demos
└── .github/workflows/        # CI/CD
```

---

## Code style

We follow a single source of truth: `pyproject.toml`.

- **Formatter & linter**: [`ruff`](https://docs.astral.sh/ruff/) (combines Black, isort, flake8, pyupgrade, …).
- **Type checker**: [`mypy`](https://mypy.readthedocs.io/) on `src/`.
- **Line length**: 100.
- **Quotes**: double.
- **Docstrings**: Google style, present-tense, full sentences.

```bash
ruff check . --fix     # fix lint
ruff format .          # format
mypy src/lake4rag      # type-check
```

`pre-commit` runs all of the above on every commit, plus an Apache 2.0 license-header check on every `.py` file. **Do not skip pre-commit.**

### Conventions

- Public types live in `lake4rag.<module>.__all__`. Internal helpers start with `_`.
- Prefer **composition over inheritance** for everything except the abstract `Base*` classes (`BaseParser`, `BaseSink`, `BaseEmbedder`, `BaseStorage`).
- No row-by-row Python loops over Polars DataFrames. If you find yourself writing one, you almost certainly want a vectorized expression.
- Optional dependencies are imported **inside the constructor** of the class that needs them, not at the top of the module, with a friendly error message:

  ```python
  try:
      import voyageai
  except ImportError as e:
      raise ImportError(
          "VoyageEmbedder requires the 'voyage' extra. "
          "Install with: pip install 'lake4rag[voyage]'"
      ) from e
  ```

This keeps `import lake4rag` itself fast and free of heavy transitive deps.

---

## Testing

```bash
# Fast unit tests (default for CI on every push)
pytest -m "not integration"

# Everything, including those that need Docker services
pytest

# A single file, with verbose output
pytest tests/unit/test_processor.py -vv

# Coverage report
pytest --cov=lake4rag --cov-report=html
open htmlcov/index.html
```

### Markers

- `@pytest.mark.slow` — anything that takes more than ~2 s.
- `@pytest.mark.integration` — needs a sink / DB process.
- `@pytest.mark.cloud` — needs real cloud credentials. **Never** run in default CI.

### What we expect from new code

- Every public class has at least one test.
- Every bug fix ships with a regression test that fails before the fix.
- New `Sink`s ship with both a unit test (mocked client) and an integration test (Docker).
- Coverage may not drop below the existing project threshold (currently **85 %**).

---

## Writing a new Sink

A `Sink` is the bridge between Gold and an external vector database. The contract is small on purpose.

```python
# src/lake4rag/sinks/my_vector_db.py
from __future__ import annotations

import polars as pl

from lake4rag.sinks.base import BaseSink, SinkWriteResult


class MyVectorDBSink(BaseSink):
    """Push Gold rows into MyVectorDB."""

    name = "my_vector_db"

    def __init__(self, *, endpoint: str, api_key: str, collection: str) -> None:
        try:
            import myvectordb  # heavy optional dep
        except ImportError as e:
            raise ImportError(
                "MyVectorDBSink requires the 'my_vector_db' extra: "
                "pip install 'lake4rag[my_vector_db]'"
            ) from e

        self._client = myvectordb.Client(endpoint, api_key=api_key)
        self._collection = collection

    # --- Required ---------------------------------------------------------

    def ensure_schema(self, *, dim: int) -> None:
        """Create / migrate the destination collection if needed."""
        ...

    def upsert(self, rows: pl.DataFrame) -> SinkWriteResult:
        """Idempotent upsert keyed by ``chunk_id``."""
        ...

    def delete(self, chunk_ids: list[str]) -> SinkWriteResult:
        """Hard-delete the given chunk_ids."""
        ...

    # --- Optional ---------------------------------------------------------

    def search(self, query_embedding: list[float], *, k: int = 5) -> pl.DataFrame:
        """Top-k similarity search. Implementing this enables `pipeline.search()`."""
        ...

    def close(self) -> None:
        self._client.close()
```

Then:

1. Add a unit test in `tests/unit/sinks/test_my_vector_db.py` (mock the SDK).
2. Add an integration test in `tests/integration/sinks/test_my_vector_db_integration.py`.
3. Add a Docker service in `tests/docker/docker-compose.yml` if the DB can run locally.
4. Register the `[my_vector_db]` extra in `pyproject.toml`.
5. Document it in `docs/modules/sinks.md` and the README's "Supported sinks" table.

---

## Writing a new Parser

See [`docs/guides/custom-parser.md`](docs/guides/custom-parser.md) for the long version. The short version:

```python
from lake4rag.parsers.base import BaseParser
import polars as pl

class MyParser(BaseParser):
    name = "my_parser"

    def parse(self, file_path: str) -> pl.DataFrame:
        text = ...   # however you like
        return pl.DataFrame(
            {
                "doc_id":   [file_path],
                "raw_text": [text],
                "metadata": [{"parser": self.name}],
            },
            schema=self.OUTPUT_SCHEMA,   # provided by BaseParser
        )
```

---

## Writing a new Embedder

```python
from lake4rag.embedder.base import BaseEmbedder

class MyEmbedder(BaseEmbedder):
    name = "my_embedder"
    dim = 1024

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # MUST be batched, MUST raise on failure (BaseEmbedder handles retry).
        ...
```

`BaseEmbedder` already gives you exponential backoff via `tenacity`, intelligent batching from a Polars DataFrame, and rate-limit-aware throttling. You just implement the actual API call.

---

## Documentation

We use [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) with [`mkdocstrings`](https://mkdocstrings.github.io/) for API reference auto-generation.

```bash
mkdocs serve     # http://127.0.0.1:8000  (live reload)
mkdocs build     # builds to ./site
```

Every public class / function should have a Google-style docstring. The API reference page is generated from those docstrings — no extra work needed.

If you add a new module, also add a corresponding page under `docs/modules/` and link it from `mkdocs.yml`.

---

## Commit messages & PR checklist

We loosely follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <short summary>

<optional body>

<optional footer>
```

`<type>` is one of: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`, `build`, `ci`.

Examples:

```
feat(sinks): add QdrantSink with payload filtering
fix(processor): handle empty chunks emitted by recursive chunker
docs(architecture): clarify CDF semantics on Gold table
```

### PR checklist

Before clicking "Ready for review", confirm:

- [ ] `pre-commit run --all-files` is green.
- [ ] `pytest -m "not integration"` is green locally.
- [ ] New / changed public APIs have docstrings.
- [ ] User-facing changes are documented (`docs/`, `README.md`, `CHANGELOG.md`).
- [ ] If you added an optional dependency, you added an extra in `pyproject.toml`.
- [ ] PR title follows Conventional Commits.
- [ ] Linked the relevant issue (or "Fixes #…").

---

## Releases

Releases are cut by maintainers from `main`. We follow [SemVer](https://semver.org/); until 1.0 minor bumps may include breaking changes (called out in `CHANGELOG.md`).

### Cutting a release

```bash
# 1. Bump the single source of truth.
make release VERSION=0.3.0
# (this rewrites src/lake4rag/_version.py and CITATION.cff)

# 2. Move CHANGELOG "Unreleased" → "0.3.0 - YYYY-MM-DD" and add the
#    compare link at the bottom.

# 3. Verify locally.
make check       # lint + format-check + mypy
make test-cov    # tests + coverage
make build-check # sdist + wheel + twine check --strict
make smoke-install

# 4. Commit + tag + push.
git add -A
git commit -m "release: v0.3.0"
git tag v0.3.0
git push --follow-tags
```

### Publishing to PyPI

Lake4Rag uses **PyPI Trusted Publishing (OIDC)** — there is no API token to manage. The release goes out automatically when you publish the GitHub Release:

1. On GitHub, open **Releases → Draft a new release** for tag `v0.3.0`. The release-drafter workflow has already populated a draft based on merged PRs since the previous tag.
2. Polish the notes, set "Latest release", and click **Publish release**.
3. `.github/workflows/publish.yml` builds sdist + wheel, runs `twine check --strict`, and uploads to https://pypi.org/project/lake4rag/ with **SLSA build provenance attestations**.

### Dry-run on TestPyPI

Before a real release you can validate the full publish path on test.pypi.org:

```
Actions → Publish → Run workflow → target: testpypi
```

The same workflow uses the `testpypi` GitHub environment + trusted publisher and prints the installable command on success.

### Repository setup (one-time, maintainers only)

The release flow depends on three GitHub artefacts that exist on the lake4rag/lake4rag repository:

1. **GitHub Pages** enabled for the `Docs` workflow (source = "GitHub Actions"). The `docs.yml` workflow deploys.
2. **PyPI Trusted Publisher** registered for the `publish.yml` workflow under the `pypi` environment (and `testpypi` environment for dry-runs). See [PyPI docs](https://docs.pypi.org/trusted-publishers/).
3. **Codecov OIDC** — no token required for public repos (set up automatically by `codecov/codecov-action@v4`).

---

## Reporting bugs / asking questions

- **Bugs**: open a GitHub issue using the bug-report template.
- **Feature ideas**: open a GitHub issue using the feature-request template.
- **Questions**: prefer GitHub Discussions over Issues.
- **Security vulnerabilities**: see [`SECURITY.md`](SECURITY.md). Do **not** open a public issue.

Thanks again. Happy hacking!
