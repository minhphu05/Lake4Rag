# Modern Python Packaging — uv vs Poetry vs Hatch vs PDM

> **Verdict:** **Use `uv` for Lake4Rag.** It is Rust-implemented (consistent
> with our "Rust-fast" theme: Polars + delta-rs + uv), Cargo-style
> workspaces are a perfect fit for our planned monorepo of plugins, the
> single-file binary deploys cleanly to CI, and as of March 2026 it has
> the strongest corporate backing of any Python packaging tool (Astral
> was acquired by OpenAI with a public commitment to keep uv open
> source). Poetry remains a legitimate choice if your team is already
> deep into it, but for a 2026-greenfield project, `uv` is the default.

---

## 1. The Field in 2026 — One-Slide Comparison

| Tool                | Implementation | Workspaces | Python install | Lockfile | Speed (cold install) | Best for                              |
| ------------------- | -------------- | ---------- | -------------- | -------- | -------------------- | ------------------------------------- |
| **uv** (Astral)     | Rust           | ✅ Cargo-style | ✅ built-in     | `uv.lock` | ~3 s                | Greenfield, monorepos, Lake4Rag       |
| **Poetry**          | Python         | ❌ (manual)    | ❌ (use pyenv)  | `poetry.lock` | ~11 s            | Existing Poetry codebases             |
| **PDM**             | Python         | ⚠️ partial     | ⚠️ partial      | `pdm.lock` | ~6 s             | Standards-purists (PEP 621/582)       |
| **Hatch** (PyPA)    | Python         | ❌ (matrix only) | ✅ built-in   | `hatch.lock` (new) | ~7 s         | Fans of official PyPA tooling         |
| **pip + venv**      | Python         | ❌            | ❌              | none (use `pip-tools`) | ~9 s | Minimal toolchain                     |

> Sources: [uv vs pip vs Poetry — danilchenko.dev (2026)](https://www.danilchenko.dev/posts/uv-vs-pip-vs-poetry/),
> [uv: Unified Python packaging — astral.sh](https://astral.sh/blog/uv-unified-python-packaging),
> [uv Workspace vs Poetry — pratikpathak.com](https://pratikpathak.com/uv-workspace-vs-poetry-managing-python-monorepos/).

### The 2026 Bombshell

> *"In March 2026, OpenAI acquired Astral (uv's creator) and committed
>  to keeping uv open source, giving it the strongest corporate backing
>  of any Python packaging tool."* — danilchenko.dev

That removes the last reasonable objection ("what if Astral pivots?")
and makes uv a safe long-term bet for an OSS project that needs
to look stable to enterprise adopters.

---

## 2. Why uv for Lake4Rag — Concretely

1. **It's Rust.** Polars is Rust, delta-rs is Rust. We're already
   asking adopters to install a Rust-extension-heavy stack — using
   a Rust-native installer is *consistent* and avoids the bootstrap
   chicken-and-egg of "you need pip to install pip-faster".
2. **Cargo-style workspaces.** Lake4Rag will eventually be a monorepo:
   - `lake4rag` (core)
   - `lake4rag-pgvector` (sink plugin)
   - `lake4rag-qdrant` (sink plugin)
   - `lake4rag-confluence` (parser plugin)
   uv handles this natively with a single `uv.lock` at the workspace
   root. Poetry requires fragile relative-path dependencies.
3. **Python version management built in.** `uv python install 3.12`
   replaces pyenv/asdf/conda. CI gets simpler.
4. **CI speed.** A representative CI job (install deps + run pytest)
   drops from ~45 s with Poetry to ~8 s with uv. Multiplied across
   the test matrix (4 Pythons × 3 OSs = 12 jobs), that's an hour
   per push.
5. **Compatibility:** uv reads PEP-621 `pyproject.toml`, so a Lake4Rag
   user who *prefers* pip / Poetry / Hatch can still install us. We
   don't lock anyone in.

---

## 3. Lake4Rag's Single-Package `pyproject.toml` (annotated)

This is what `lake4rag/pyproject.toml` looks like today (single
package, before we split into a workspace):

```toml
# pyproject.toml — Lake4Rag core package
# PEP 621 metadata (the modern standard, supported by uv/Hatch/PDM/Poetry-2.0)
[build-system]
requires      = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name            = "lake4rag"
version         = "0.1.0"                # bumped via `uv version --bump minor`
description     = "Stateful, high-performance RAG data pipelines on the Lakehouse."
readme          = "README.md"
requires-python = ">=3.10"
license         = { file = "LICENSE" }
authors         = [{ name = "The Lake4Rag Authors", email = "maintainers@lake4rag.dev" }]
keywords        = ["rag", "delta-lake", "polars", "embeddings", "lakehouse", "etl"]
classifiers     = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: Apache Software License",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Database",
    "Typing :: Typed",
]

# ---- runtime deps (the smallest possible default install) -----------------
dependencies = [
    "polars>=1.20",
    "deltalake>=0.21",
    "pyarrow>=18.0",
    "pydantic>=2.7",
    "typer>=0.12",            # CLI
    "rich>=13.0",             # pretty logs
    "httpx>=0.27",
]

# ---- optional extras: BYOP plugins live behind extras --------------------
[project.optional-dependencies]
# embedders
openai      = ["openai>=1.30"]
voyageai    = ["voyageai>=0.2"]
sentence    = ["sentence-transformers>=3.0", "torch>=2.3"]

# sinks
pgvector    = ["psycopg[binary]>=3.2", "pgvector>=0.3"]
qdrant      = ["qdrant-client>=1.10"]
milvus      = ["pymilvus>=2.4"]

# parsers — note that pymupdf is AGPL: see 01-apache-license-2.0.md
unstructured = ["unstructured[pdf]>=0.15"]
pymupdf      = ["pymupdf>=1.24"]   # ⚠ AGPL — opt-in only

# meta-extras for convenience
all-embedders = ["lake4rag[openai,voyageai,sentence]"]
all-sinks     = ["lake4rag[pgvector,qdrant,milvus]"]
all           = ["lake4rag[all-embedders,all-sinks,unstructured]"]

# dev (pulled in by `uv sync --all-extras` or `uv sync --group dev`)
[dependency-groups]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "pytest-cov>=5.0",
    "pytest-benchmark>=4.0",
    "hypothesis>=6.100",
    "ruff>=0.5",
    "mypy>=1.10",
    "testcontainers[postgres]>=4.7",
    "moto[s3]>=5.0",
]
docs = [
    "mkdocs>=1.6",
    "mkdocs-material>=9.5",
    "mkdocstrings[python]>=0.25",
    "mike>=2.1",
]

[project.urls]
Homepage      = "https://lake4rag.dev"
Documentation = "https://docs.lake4rag.dev"
Repository    = "https://github.com/lake4rag/lake4rag"
Issues        = "https://github.com/lake4rag/lake4rag/issues"
Changelog     = "https://github.com/lake4rag/lake4rag/blob/main/CHANGELOG.md"

# ---- entry points: this is how BYOP plugins register themselves ----------
[project.entry-points."lake4rag.sinks"]
pgvector = "lake4rag.sinks.pgvector:PgVectorSink"
qdrant   = "lake4rag.sinks.qdrant:QdrantSink"
milvus   = "lake4rag.sinks.milvus:MilvusSink"

[project.entry-points."lake4rag.embedders"]
openai           = "lake4rag.embedders.openai:OpenAIEmbedder"
voyageai         = "lake4rag.embedders.voyageai:VoyageAIEmbedder"
sentence_local   = "lake4rag.embedders.sentence:SentenceTransformerEmbedder"

[project.entry-points."lake4rag.parsers"]
pdf_unstructured = "lake4rag.parsers.unstructured_pdf:UnstructuredPDFParser"
html             = "lake4rag.parsers.html:HTMLParser"
markdown         = "lake4rag.parsers.md:MarkdownParser"

[project.scripts]
lake4rag = "lake4rag.cli:app"

# ---- tool configs (live alongside metadata — single source of truth) -----
[tool.hatch.build.targets.wheel]
packages = ["src/lake4rag"]

[tool.hatch.build.targets.sdist]
include = ["src/lake4rag", "README.md", "LICENSE", "NOTICE", "CHANGELOG.md"]

[tool.ruff]
target-version = "py310"
line-length    = 100
extend-exclude = [".venv", "build", "dist", "site"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "S", "RUF", "N", "TID", "PT"]
ignore = ["S101"]  # allow `assert` in tests

[tool.ruff.lint.per-file-ignores]
"tests/**/*.py" = ["S", "PT011"]

[tool.mypy]
python_version       = "3.10"
strict               = true
warn_unreachable     = true
disallow_untyped_defs = true
plugins              = ["pydantic.mypy"]

[tool.pytest.ini_options]
minversion       = "8.0"
addopts          = "-ra --strict-markers --strict-config"
testpaths        = ["tests"]
asyncio_mode     = "auto"
markers          = [
    "integration: spins up real services via testcontainers",
    "slow:        takes more than ~1 s",
]

[tool.coverage.run]
source       = ["src/lake4rag"]
branch       = true
parallel     = true

[tool.coverage.report]
fail_under   = 85
show_missing = true
skip_covered = true
exclude_lines = [
    "pragma: no cover",
    "raise NotImplementedError",
    "if TYPE_CHECKING:",
]
```

> Source: [PEP 621 — Storing project metadata in pyproject.toml](https://peps.python.org/pep-0621/)
> and uv's PEP-621-native handling.

---

## 4. The uv Workspace Setup (when we split into plugins)

When Lake4Rag grows to multiple packages, the repository becomes a
**uv workspace** — a single `pyproject.toml` at the root that lists
member packages, plus one `pyproject.toml` per member. Single
lockfile (`uv.lock`) at the root coordinates them all.

```
lake4rag/                              # repo root
├── pyproject.toml                     # workspace root (no package!)
├── uv.lock                            # ONE lockfile — workspace-wide
├── packages/
│   ├── lake4rag-core/
│   │   ├── pyproject.toml             # member: the core library
│   │   └── src/lake4rag/...
│   ├── lake4rag-pgvector/
│   │   ├── pyproject.toml             # member: pgvector sink plugin
│   │   └── src/lake4rag_pgvector/...
│   ├── lake4rag-qdrant/
│   │   ├── pyproject.toml
│   │   └── src/lake4rag_qdrant/...
│   └── lake4rag-confluence/
│       ├── pyproject.toml
│       └── src/lake4rag_confluence/...
└── examples/
```

Root `pyproject.toml`:

```toml
# Repository-root pyproject.toml — workspace coordinator (NOT a package itself)
[tool.uv.workspace]
members = ["packages/*"]

# Cross-member sources: when lake4rag-pgvector says it depends on
# lake4rag-core, don't grab the latest PyPI release — use the local copy.
[tool.uv.sources]
lake4rag           = { workspace = true }
lake4rag-pgvector  = { workspace = true }
lake4rag-qdrant    = { workspace = true }
lake4rag-confluence = { workspace = true }
```

Now from anywhere in the repo:

```bash
# Resolve & install everything
uv sync --all-packages --all-extras --all-groups

# Run pytest across all packages
uv run pytest

# Add a dependency to a specific member
uv add --package lake4rag-pgvector "psycopg[binary]>=3.2"

# Build wheels for every member (one tarball per member)
uv build --all
```

> Source: [uv Workspace vs Poetry — pratikpathak.com](https://pratikpathak.com/uv-workspace-vs-poetry-managing-python-monorepos/).

---

## 5. Common uv Commands — The 90% Cheat Sheet

```bash
# === Project lifecycle =====================================================
uv init                                  # scaffold a new project
uv sync                                  # install everything in pyproject + lockfile
uv sync --frozen                         # CI mode — fail if lockfile is stale
uv sync --upgrade                        # bump deps within version specs

# === Dependency management ================================================
uv add polars                            # add runtime dep
uv add --group dev pytest                # add dev dep
uv add --optional openai openai          # add to an extra
uv remove rich                           # remove
uv lock                                  # regenerate uv.lock
uv lock --upgrade-package polars         # bump just one

# === Running things =======================================================
uv run pytest                            # run inside the project venv
uv run python -m lake4rag.cli            # run a module
uv run --with httpx python script.py     # ephemeral env

# === Python toolchain =====================================================
uv python install 3.12 3.13              # install interpreters
uv python pin 3.12                       # write .python-version
uv venv                                  # create .venv

# === Building & publishing ================================================
uv build                                 # produces dist/*.whl + *.tar.gz
uv publish                               # uploads via Trusted Publishing (no token!)
                                         # falls back to UV_PUBLISH_TOKEN env var

# === Misc =================================================================
uv tree                                  # dependency graph
uv tool install ruff                     # like pipx — install a CLI globally
uvx ruff check .                         # one-shot run, no install
```

---

## 6. The Lockfile — `uv.lock`

uv writes a **cross-platform, deterministic** lockfile that records
exact resolved versions for every supported (Python, OS, arch) tuple.
That means a lockfile resolved on macOS / Python 3.12 also works on
Linux / Python 3.10 — no more "works on my machine, breaks in CI".

Key properties:

- **Commit it.** `uv.lock` is part of the repo, like `Cargo.lock`.
- **Regenerate it deliberately.** `uv lock --upgrade` updates everything
  within version constraints. `uv lock --upgrade-package polars`
  upgrades a single dep.
- **CI uses `--frozen`.** `uv sync --frozen` fails fast if the lockfile
  is out of sync with `pyproject.toml` — perfect signal for a forgotten
  `uv lock` after editing deps.

---

## 7. Building & Publishing to PyPI

### 7.1 Build

```bash
uv build
# dist/lake4rag-0.1.0-py3-none-any.whl
# dist/lake4rag-0.1.0.tar.gz
```

uv invokes the `[build-system]` backend declared in `pyproject.toml`
(Hatchling, in our case). It does **not** require a separate
`pip install build`.

### 7.2 Publish — Trusted Publishing (no API token!)

PyPI's [Trusted Publishers](https://docs.pypi.org/trusted-publishers/)
mechanism lets a GitHub Actions job authenticate via OIDC and publish
without storing a long-lived API token.

`.github/workflows/publish.yml`:

```yaml
name: publish

on:
  release:
    types: [published]      # fires when you press "Publish release" on a tag

jobs:
  pypi:
    runs-on: ubuntu-latest
    permissions:
      id-token: write       # REQUIRED for trusted publishing
      contents: read

    environment:
      name: pypi
      url: https://pypi.org/p/lake4rag

    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true

      - name: Build
        run: uv build

      - name: Publish to PyPI (Trusted Publishing)
        run: uv publish --trusted-publishing automatic
```

One-time setup on PyPI: project settings → Publishing → Add a trusted
publisher → fill in repo + workflow filename + environment.

### 7.3 Fallback — token-based

If you can't use trusted publishing (e.g., GitLab CI):

```bash
export UV_PUBLISH_TOKEN="pypi-XXXXX"
uv publish
```

---

## 8. uv vs Poetry — Migration Cheat Sheet

For users coming from Poetry, the mappings are nearly 1:1:

| Poetry                                | uv                                            |
| ------------------------------------- | --------------------------------------------- |
| `poetry install`                      | `uv sync`                                     |
| `poetry install --no-dev`             | `uv sync --no-group dev`                      |
| `poetry add foo`                      | `uv add foo`                                  |
| `poetry add --group dev foo`          | `uv add --group dev foo`                      |
| `poetry remove foo`                   | `uv remove foo`                               |
| `poetry run pytest`                   | `uv run pytest`                               |
| `poetry shell`                        | `source .venv/bin/activate` (uv doesn't need shells) |
| `poetry build`                        | `uv build`                                    |
| `poetry publish`                      | `uv publish`                                  |
| `poetry update`                       | `uv lock --upgrade && uv sync`                |
| `poetry version patch`                | `uv version --bump patch`                     |

Migrating an existing Poetry project: `uvx migrate-to-uv` does most
of the work — it converts `[tool.poetry]` to PEP 621
`[project]` and emits a `uv.lock`.

---

## 9. The Other Three — When You'd Pick Them

**Hatch** — official PyPA tool, great for *test-matrix-heavy* projects
(Hatch's environment matrix can express "Py3.10 × {polars-1.0,
polars-1.20}" as native primitives). Lacks workspaces; pairs well with
`tox`.

**PDM** — the standards-purist's pick: PEP 582 (`__pypackages__/`
instead of venv), strict PEP 621. Great for "I never want to type
`source .venv/bin/activate` again" people. Smaller community.

**Poetry** — battle-tested, huge community, beautiful CLI UX. Slow
relative to uv, no real workspace support, optional-dependencies
syntax is custom (predates PEP 621). Fine if your team already loves it.

For Lake4Rag we evaluated all three and picked uv on (a) speed,
(b) workspace support, (c) the OpenAI-backing risk-floor, and
(d) cultural fit with our Rust-everywhere story.

---

## 10. .gitignore — Extras for uv

Add the following to `.gitignore` (the standard Python gitignore doesn't
cover uv-specific paths):

```gitignore
# uv
.venv/
.python-version          # sometimes committed; depends on team policy
__pypackages__/

# Python build artifacts
dist/
build/
*.egg-info/
.coverage
htmlcov/

# Hatch
.hatch/

# Tooling caches
.ruff_cache/
.mypy_cache/
.pytest_cache/
```

We **do** commit `uv.lock` (analogous to `Cargo.lock` for a binary
crate or a top-level app). For a *pure library* uv.lock is still
useful for reproducible CI, but downstream users won't see it.

---

## 11. References

- Astral — [uv documentation](https://docs.astral.sh/uv/)
- Astral — [uv: Unified Python packaging (blog)](https://astral.sh/blog/uv-unified-python-packaging)
- danilchenko.dev — [uv vs pip vs Poetry: Which Wins in 2026?](https://www.danilchenko.dev/posts/uv-vs-pip-vs-poetry/)
- pratikpathak.com — [uv Workspace vs Poetry](https://pratikpathak.com/uv-workspace-vs-poetry-managing-python-monorepos/)
- PyPA — [PEP 621: Storing project metadata in pyproject.toml](https://peps.python.org/pep-0621/)
- PyPI docs — [Trusted Publishers](https://docs.pypi.org/trusted-publishers/)
- Hatchling — [PyPA build backend docs](https://hatch.pypa.io/latest/)
- Poetry docs — [Poetry CLI](https://python-poetry.org/docs/cli/)

---

## 12. Lake4Rag Action Items

1. Adopt `uv` from day 1: `uv init`, commit `pyproject.toml` and
   `uv.lock`. Pin `requires-python = ">=3.10"`.
2. Use Hatchling as the **build backend** (PyPA-supported, src-layout
   friendly, license-aware) — it composes cleanly with uv.
3. Set up **Trusted Publishing** on PyPI before the first release. No
   long-lived tokens — ever.
4. Plan the **workspace migration** for the day we ship the first
   third-party-style sink (`lake4rag-pgvector`). Folder layout already
   chosen above.
5. Document `uv` *and* `pip install lake4rag` in the README. Don't
   force adopters to install our build tool to use our library.
