# GitHub Project Structure — Standard Python OSS Layout for Lake4Rag

> **Verdict:** Use the **`src/` layout**, **PEP 621 `pyproject.toml`** with
> **Hatchling** as the build backend, and the full GitHub community-health
> file set (`.github/**`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
> `SECURITY.md`, `CHANGELOG.md`). This is what Polars, Delta-rs, Pydantic,
> Hatch, and uv all do — it's the modern Python OSS baseline.

---

## 1. `src/` Layout vs Flat Layout

### Why `src/` Wins for Libraries

| Concern                                          | Flat Layout                       | `src/` Layout                                          |
| ------------------------------------------------ | --------------------------------- | ------------------------------------------------------ |
| `import lake4rag` works from project root?       | Yes (the trap)                    | No — forces editable install                           |
| Catches missing `package_data` / wheel mistakes? | No — runs against working tree    | **Yes** — must match what users will install           |
| `pytest` against installed code, not source?     | Hard                              | **Default**                                            |
| Avoids accidental cwd-relative imports?          | No                                | **Yes**                                                |
| Cleaner `pyproject.toml` build config?           | Same                              | Same                                                   |
| Risk of importing `tests/` as a package?         | High                              | **Low**                                                |

The PyPA explicitly **recommends `src/` for libraries**. Flat layout is fine
for application repos that will never be packaged. Lake4Rag is a library →
**use `src/`**.

> Source: <https://packaging.python.org/discussions/src-layout-vs-flat-layout>

---

## 2. The Canonical Lake4Rag File Tree

```
lake4rag/                              # repo root
├── .github/
│   ├── workflows/
│   │   ├── test.yml                   # PR + push CI
│   │   ├── publish.yml                # tag → PyPI (trusted publishing)
│   │   ├── docs.yml                   # docs → GH Pages
│   │   ├── codeql.yml                 # security scanning
│   │   └── release-drafter.yml        # auto-draft GH releases
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml
│   │   ├── feature_request.yml
│   │   ├── question.yml
│   │   └── config.yml                 # disables blank issues
│   ├── PULL_REQUEST_TEMPLATE.md
│   ├── FUNDING.yml                    # sponsors / open collective
│   ├── dependabot.yml                 # weekly dep updates
│   ├── CODEOWNERS                     # auto-request reviews
│   └── release-drafter.yml            # release notes config
│
├── docs/
│   ├── index.md
│   ├── concepts/
│   │   ├── medallion.md
│   │   ├── stateful-rag.md
│   │   └── byop.md
│   ├── guide/
│   │   ├── quickstart.md
│   │   ├── parsers.md
│   │   ├── embedders.md
│   │   └── sinks.md
│   ├── reference/
│   │   └── api.md                     # mkdocstrings auto-generates
│   ├── tutorials/
│   │   └── vietnamese-law-rag.md
│   ├── stylesheets/extra.css
│   ├── overrides/                     # MkDocs Material theme overrides
│   └── gen_ref_pages.py               # mkdocs-gen-files hook
│
├── examples/
│   ├── 01_quickstart.py
│   ├── 02_pgvector_pipeline.py
│   ├── 03_incremental_sync_cdf.py
│   ├── 04_custom_parser.py
│   └── README.md
│
├── src/
│   └── lake4rag/
│       ├── __init__.py                # exposes the public API
│       ├── _version.py                # populated by hatch-vcs (optional)
│       ├── py.typed                   # PEP 561 marker
│       ├── cli.py
│       ├── config.py
│       ├── pipeline.py
│       ├── parsers/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── pdf.py
│       │   └── html.py
│       ├── chunkers/
│       ├── embedder/
│       ├── sinks/
│       ├── storage/
│       └── utils/
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_pipeline.py
│   │   ├── test_chunkers.py
│   │   └── test_property_based.py     # hypothesis
│   ├── integration/
│   │   ├── test_pgvector_e2e.py       # testcontainers
│   │   └── test_qdrant_e2e.py
│   └── fixtures/
│       ├── sample.pdf
│       └── sample.html
│
├── benchmarks/                        # pytest-benchmark
│   └── bench_chunkers.py
│
├── .gitignore
├── .gitattributes
├── .editorconfig
├── .pre-commit-config.yaml
├── .licenserc.yaml                    # apache/skywalking-eyes
├── .python-version                    # for pyenv / uv
├── README.md
├── LICENSE
├── NOTICE
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
├── ROADMAP.md                         # optional but encouraged
├── GOVERNANCE.md                      # optional, helpful for adoption
├── pyproject.toml
├── uv.lock                            # pinned, committed
└── mkdocs.yml
```

---

## 3. PEP 621 `pyproject.toml` — Fully Annotated

This is the canonical Lake4Rag `pyproject.toml`. Each section is annotated
to explain *why*.

```toml
# ---------------------------------------------------------------------------
# Build System (PEP 517/518) — declares which backend builds the wheel.
# Hatchling is fast, pure-Python, supports VCS-based versioning, and is the
# PyPA "officially recommended" backend (used by Hatch).
# ---------------------------------------------------------------------------
[build-system]
requires = ["hatchling>=1.21", "hatch-vcs>=0.4"]
build-backend = "hatchling.build"

# ---------------------------------------------------------------------------
# PEP 621 [project] table — the canonical place for ALL package metadata.
# Don't put metadata in setup.py or setup.cfg anymore.
# ---------------------------------------------------------------------------
[project]
name = "lake4rag"
dynamic = ["version"]                      # populated from git tags by hatch-vcs
description = "High-performance, stateful RAG data pipeline framework leveraging Polars + delta-rs and the Medallion Architecture."
readme = "README.md"
requires-python = ">=3.10"
license = { text = "Apache-2.0" }          # SPDX expression preferred (PEP 639)
authors = [
    { name = "The Lake4Rag Authors", email = "maintainers@lake4rag.dev" },
]
maintainers = [
    { name = "The Lake4Rag Authors", email = "maintainers@lake4rag.dev" },
]
keywords = [
    "rag", "retrieval-augmented-generation", "vector-database",
    "delta-lake", "polars", "medallion-architecture", "lakehouse",
    "embeddings", "data-engineering", "etl",
]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "Intended Audience :: Information Technology",
    "License :: OSI Approved :: Apache Software License",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Database",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Software Development :: Libraries :: Python Modules",
    "Typing :: Typed",
]

# Core runtime — KEEP IT MINIMAL. Anything heavy goes into extras.
dependencies = [
    "polars>=1.0.0",
    "deltalake>=0.18.0",
    "pyarrow>=14.0.0",
    "pydantic>=2.5.0",
    "tenacity>=8.2.0",
    "PyYAML>=6.0",
    "rich>=13.0",
    "typing-extensions>=4.9; python_version < '3.12'",
    "tzdata>=2024.1; sys_platform == 'win32' or sys_platform == 'darwin'",
]

[project.optional-dependencies]
# Parser extras (BYOP — opt-in)
pdf      = ["pypdfium2>=4.30"]                 # Apache-2.0 default
pdf-mupdf = ["PyMuPDF>=1.23.0"]                # AGPL-3.0 — opt-in only
tokenizers = ["tiktoken>=0.7.0"]

# Embedder extras
voyage = ["voyageai>=0.2.0"]
openai = ["openai>=1.30.0"]
local  = ["sentence-transformers>=2.7.0"]

# Sentence segmenters
sentencers = ["blingfire>=0.1.8", "nltk>=3.8"]

# Sink extras
pgvector  = ["psycopg[binary,pool]>=3.1.0", "pgvector>=0.2.5"]
mongodb   = ["pymongo>=4.6.0"]
qdrant    = ["qdrant-client>=1.9.0"]
milvus    = ["pymilvus>=2.4.0"]
pinecone  = ["pinecone-client>=4.0.0"]

# Cloud storage
azure = ["azure-identity>=1.15.0", "azure-storage-blob>=12.19.0"]
aws   = ["boto3>=1.34.0"]
gcs   = ["google-cloud-storage>=2.14.0"]

all = [
    "lake4rag[pdf,tokenizers,voyage,openai,local,sentencers,pgvector,mongodb,qdrant,milvus,pinecone,azure,aws,gcs]",
]

dev = [
    "pytest>=7.4",
    "pytest-cov>=4.1",
    "pytest-asyncio>=0.23",
    "pytest-mock>=3.12",
    "pytest-benchmark>=4.0",
    "hypothesis>=6.100",
    "testcontainers[postgres]>=4.0",
    "moto[s3]>=5.0",
    "ruff>=0.4.0",
    "mypy>=1.8",
    "pre-commit>=3.6",
    "build>=1.0",
]

docs = [
    "mkdocs-material>=9.5.0",
    "mkdocstrings[python]>=0.24.0",
    "mkdocs-gen-files>=0.5.0",
    "mkdocs-literate-nav>=0.6",
    "mkdocs-section-index>=0.3",
    "mike>=2.0",
    "pymdown-extensions>=10.7",
]

[project.urls]
Homepage      = "https://github.com/lake4rag/lake4rag"
Documentation = "https://lake4rag.github.io/lake4rag/"
Repository    = "https://github.com/lake4rag/lake4rag"
Issues        = "https://github.com/lake4rag/lake4rag/issues"
Changelog     = "https://github.com/lake4rag/lake4rag/blob/main/CHANGELOG.md"
Discussions   = "https://github.com/lake4rag/lake4rag/discussions"
Sponsor       = "https://github.com/sponsors/lake4rag"

# Console scripts (PEP 621)
[project.scripts]
lake4rag = "lake4rag.cli:main"

# Plugin entry points (BYOP — see file 07)
[project.entry-points."lake4rag.parsers"]
pdf  = "lake4rag.parsers.pdf:PypdfiumParser"
html = "lake4rag.parsers.html:HtmlParser"

[project.entry-points."lake4rag.embedders"]
openai = "lake4rag.embedder.openai:OpenAIEmbedder"
voyage = "lake4rag.embedder.voyage:VoyageEmbedder"
local  = "lake4rag.embedder.local:LocalEmbedder"

[project.entry-points."lake4rag.sinks"]
pgvector = "lake4rag.sinks.pgvector:PgVectorSink"
qdrant   = "lake4rag.sinks.qdrant:QdrantSink"
milvus   = "lake4rag.sinks.milvus:MilvusSink"
pinecone = "lake4rag.sinks.pinecone:PineconeSink"

# ---------------------------------------------------------------------------
# Hatch / Hatchling backend configuration
# ---------------------------------------------------------------------------
[tool.hatch.version]
source = "vcs"                              # version derived from git tag

[tool.hatch.build.hooks.vcs]
version-file = "src/lake4rag/_version.py"

[tool.hatch.build.targets.wheel]
packages = ["src/lake4rag"]

[tool.hatch.build.targets.sdist]
include = [
    "/src",
    "/tests",
    "/docs",
    "/examples",
    "README.md",
    "LICENSE",
    "NOTICE",
    "CHANGELOG.md",
]

# ---------------------------------------------------------------------------
# Ruff (lint + format) — replaces flake8, isort, pyupgrade, autoflake, black
# ---------------------------------------------------------------------------
[tool.ruff]
line-length = 100
target-version = "py310"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "C4", "UP", "SIM", "RUF", "PTH", "PT", "TID"]
ignore = ["E501", "B008"]

[tool.ruff.lint.per-file-ignores]
"tests/**/*.py"   = ["B011", "B017", "E402"]
"examples/**/*.py" = ["E402", "F401"]

[tool.ruff.format]
quote-style = "double"
indent-style = "space"

# ---------------------------------------------------------------------------
# Mypy
# ---------------------------------------------------------------------------
[tool.mypy]
python_version = "3.10"
strict_optional = true
warn_unused_ignores = true
warn_redundant_casts = true
ignore_missing_imports = true
disallow_untyped_defs = false
follow_imports = "silent"
plugins = ["pydantic.mypy"]

# ---------------------------------------------------------------------------
# Pytest
# ---------------------------------------------------------------------------
[tool.pytest.ini_options]
minversion = "7.0"
addopts = ["-ra", "--strict-markers", "--strict-config"]
testpaths = ["tests"]
asyncio_mode = "auto"
markers = [
    "slow: tests >1s",
    "integration: requires external services",
    "cloud: requires cloud credentials",
]
filterwarnings = [
    "error",
    "ignore::DeprecationWarning:pydantic.*",
]

# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------
[tool.coverage.run]
source = ["src/lake4rag"]
branch = true
omit = ["*/tests/*", "*/_version.py", "*/cli.py"]

[tool.coverage.report]
exclude_lines = [
    "pragma: no cover",
    "raise NotImplementedError",
    "if TYPE_CHECKING:",
    "if __name__ == .__main__.:",
]
fail_under = 85

# ---------------------------------------------------------------------------
# uv (workspace + sources)
# ---------------------------------------------------------------------------
[tool.uv]
dev-dependencies = []   # mirrors [project.optional-dependencies].dev
```

> Sources:
> - PEP 621 — <https://peps.python.org/pep-0621/>
> - pyproject.toml spec — <https://packaging.python.org/specifications/pyproject-toml>
> - Hatch — <https://hatch.pypa.io/>

---

## 4. `README.md` — The Hero of the Repo

A README is *the* conversion funnel for a new OSS project. Aim for the
"5-second scan, 30-second decision" shape used by Polars, Pydantic, FastAPI.

```markdown
<p align="center">
  <img src="docs/assets/logo.svg" alt="Lake4Rag" width="200"/>
</p>

<h1 align="center">Lake4Rag</h1>

<p align="center">
  <strong>High-performance, stateful RAG data pipelines on the Lakehouse.</strong>
</p>

<p align="center">
  Polars + delta-rs &middot; Medallion architecture &middot; Bring Your Own Parser/Embedder/Sink
</p>

<p align="center">
  <a href="https://pypi.org/project/lake4rag/"><img src="https://img.shields.io/pypi/v/lake4rag.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/lake4rag/"><img src="https://img.shields.io/pypi/pyversions/lake4rag.svg" alt="Python versions"></a>
  <a href="https://github.com/lake4rag/lake4rag/actions/workflows/test.yml"><img src="https://github.com/lake4rag/lake4rag/actions/workflows/test.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/lake4rag/lake4rag"><img src="https://codecov.io/gh/lake4rag/lake4rag/branch/main/graph/badge.svg" alt="Coverage"></a>
  <a href="https://lake4rag.github.io/lake4rag/"><img src="https://img.shields.io/badge/docs-mkdocs--material-526CFE?logo=materialformkdocs" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

---

## What is Lake4Rag?

Lake4Rag is an open-source Python framework for building **stateful**,
**high-performance** RAG (Retrieval-Augmented Generation) data pipelines
on top of the **Lakehouse** pattern.

- ⚡ **Polars + delta-rs** — Rust-to-Rust all the way down
- 🥉🥈🥇 **Medallion architecture** — Bronze → Silver → Gold
- 🔌 **BYOP** — Bring Your Own Parser, Embedder, Sink
- 🔄 **Stateful** — Delta Change Data Feed for incremental vector-DB sync
- 📜 **Apache 2.0** — enterprise-friendly licensing

## 60-Second Quickstart

\`\`\`bash
pip install "lake4rag[pdf,openai,pgvector]"
\`\`\`

\`\`\`python
from lake4rag import Pipeline

pipe = Pipeline.from_yaml("pipeline.yaml")
pipe.run()                       # full ingest
pipe.sync_incremental()          # CDF-based delta to Postgres
\`\`\`

## Architecture

![Lake4Rag Medallion Architecture](docs/assets/architecture.svg)

## Documentation

- [Concepts](https://lake4rag.github.io/lake4rag/concepts/) · [Guide](https://lake4rag.github.io/lake4rag/guide/) · [API Reference](https://lake4rag.github.io/lake4rag/reference/) · [Tutorials](https://lake4rag.github.io/lake4rag/tutorials/)

## Contributing

We use [DCO sign-off](CONTRIBUTING.md#dco). PRs welcome — see [`good first issue`](https://github.com/lake4rag/lake4rag/labels/good%20first%20issue).

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
```

---

## 5. `CONTRIBUTING.md`

```markdown
# Contributing to Lake4Rag

Thanks for your interest in Lake4Rag! Contributions of all kinds are welcome
— code, docs, examples, bug reports, and ideas.

## Code of Conduct

This project follows the [Contributor Covenant 2.1](CODE_OF_CONDUCT.md).
By participating, you agree to abide by its terms.

## Quick Dev Setup

\`\`\`bash
# 1. Fork & clone
git clone https://github.com/<you>/lake4rag.git
cd lake4rag

# 2. Install uv (one-time, ~50 MB, Rust-fast)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Sync the dev environment (creates .venv, installs editable + extras)
uv sync --all-extras --dev

# 4. Install pre-commit hooks
uv run pre-commit install

# 5. Run the test suite
uv run pytest -q
\`\`\`

## Code Style

- **Format & lint:** `ruff` (`uv run ruff check . && uv run ruff format .`)
- **Type-check:** `mypy` (`uv run mypy src`)
- **Imports:** `ruff` handles isort
- **Docstrings:** Google style — picked up by mkdocstrings

Pre-commit will run all of the above on every commit.

## Tests

- **Unit tests:** `uv run pytest tests/unit`
- **Integration tests:** `uv run pytest tests/integration -m integration`
- **Coverage target:** ≥ 85%

When adding a feature, add at least one unit test and update the relevant
docs page under `docs/`.

## DCO Sign-Off (Required)

We use the [Developer Certificate of Origin (DCO)](https://developercertificate.org/)
in lieu of a CLA. Sign every commit with `-s`:

\`\`\`bash
git commit -s -m "feat(sinks): add MongoDB Atlas Vector Search"
\`\`\`

CI will fail on unsigned commits. Forgot? Amend with
`git commit --amend --signoff`.

## Pull Request Checklist

- [ ] Branch from `main`, named `<type>/<short-desc>` (e.g. `feat/qdrant-grpc`)
- [ ] Tests added or updated
- [ ] Docs updated (`docs/**`)
- [ ] `CHANGELOG.md` entry under `## [Unreleased]`
- [ ] All commits signed off (DCO)
- [ ] CI green

## Conventional Commits

We use [Conventional Commits](https://www.conventionalcommits.org/):

\`\`\`
feat(parsers): add HTML parser via selectolax
fix(pgvector): handle empty COPY batch
docs: clarify CDF semantics for deletes
refactor: extract chunker base class
chore(deps): bump deltalake to 0.19.1
\`\`\`

This drives release-drafter and our auto-CHANGELOG.

## Reporting Bugs / Requesting Features

Use the issue templates under `.github/ISSUE_TEMPLATE/`. For security issues,
see [SECURITY.md](SECURITY.md) — please do **not** open a public issue.

## Governance

See [GOVERNANCE.md](GOVERNANCE.md) for our maintainership model.
```

---

## 6. `CODE_OF_CONDUCT.md` — Contributor Covenant 2.1

Use the verbatim Contributor Covenant 2.1 text from
<https://www.contributor-covenant.org/version/2/1/code_of_conduct/>.
Substitute the enforcement contact line with:

```markdown
Instances of abusive, harassing, or otherwise unacceptable behavior may be
reported to the community leaders responsible for enforcement at
**conduct@lake4rag.dev**. All complaints will be reviewed and investigated
promptly and fairly.
```

> Source: <https://www.contributor-covenant.org/version/2/1/code_of_conduct/>

---

## 7. `SECURITY.md`

```markdown
# Security Policy

## Supported Versions

We maintain security fixes for the latest **minor** release on each major
line. Pre-1.0, only the latest minor receives fixes.

| Version    | Supported          |
| ---------- | ------------------ |
| 0.x.latest | :white_check_mark: |
| < 0.x      | :x:                |

## Reporting a Vulnerability

**Please do not open a public GitHub issue.** Instead:

1. Use [GitHub's private vulnerability reporting](https://github.com/lake4rag/lake4rag/security/advisories/new).
2. Or email **security@lake4rag.dev** with PGP-encrypted details
   (key in `KEYS`).

We acknowledge within **2 business days** and aim to publish a fix within
**90 days** (CVE-coordinated when applicable).

## Disclosure Policy

We follow [coordinated disclosure](https://en.wikipedia.org/wiki/Coordinated_vulnerability_disclosure).
Once a fix is released, we publish an advisory crediting the reporter
(unless they prefer anonymity).
```

> GitHub renders this as the "Security" tab automatically.

---

## 8. `CHANGELOG.md` — Keep a Changelog Format

```markdown
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Qdrant gRPC transport for sink (#142)
- `lake4rag.testing.conformance` reusable suite for sink authors (#138)

### Fixed
- Avoid double-delete when CDF emits `update_preimage` followed by `delete` (#147)

## [0.2.0] - 2026-04-12

### Added
- BYOP entry-point discovery for parsers/embedders/sinks (#101)
- pgvector COPY batched upsert (3.4× faster than INSERT) (#118)

### Changed
- Bumped `deltalake` to `>=0.18` for `load_cdf` API (#103)

### Deprecated
- `Pipeline.run_full()` — use `Pipeline.run()` instead. Removal in 0.4.

## [0.1.0] - 2026-01-20

### Added
- Initial alpha release.

[Unreleased]: https://github.com/lake4rag/lake4rag/compare/v0.2.0...HEAD
[0.2.0]:      https://github.com/lake4rag/lake4rag/compare/v0.1.0...v0.2.0
[0.1.0]:      https://github.com/lake4rag/lake4rag/releases/tag/v0.1.0
```

> Source: <https://keepachangelog.com/en/1.1.0/>

---

## 9. Issue & PR Templates

### `.github/ISSUE_TEMPLATE/bug_report.yml`

```yaml
name: 🐛 Bug Report
description: Report a reproducible bug
title: "bug: <short description>"
labels: ["bug", "needs-triage"]
body:
  - type: markdown
    attributes:
      value: |
        Thanks for taking the time to file a bug report!
        Please search [existing issues](https://github.com/lake4rag/lake4rag/issues?q=is%3Aissue+) first.
  - type: input
    id: version
    attributes:
      label: Lake4Rag version
      description: Output of `pip show lake4rag | grep Version`
      placeholder: "0.2.0"
    validations: { required: true }
  - type: input
    id: python
    attributes:
      label: Python version
      placeholder: "3.12.4"
    validations: { required: true }
  - type: dropdown
    id: os
    attributes:
      label: Operating System
      options: [Linux, macOS, Windows, Other]
    validations: { required: true }
  - type: textarea
    id: reproduce
    attributes:
      label: Reproducer
      description: A minimal, runnable Python snippet.
      render: python
    validations: { required: true }
  - type: textarea
    id: expected
    attributes:
      label: Expected behavior
    validations: { required: true }
  - type: textarea
    id: actual
    attributes:
      label: Actual behavior (full traceback)
      render: shell
    validations: { required: true }
  - type: checkboxes
    id: terms
    attributes:
      label: Code of Conduct
      options:
        - label: I agree to follow this project's Code of Conduct.
          required: true
```

### `.github/ISSUE_TEMPLATE/feature_request.yml`

```yaml
name: 💡 Feature Request
description: Propose a new feature or enhancement
title: "feat: <short description>"
labels: ["enhancement", "needs-triage"]
body:
  - type: textarea
    id: problem
    attributes:
      label: What problem are you trying to solve?
    validations: { required: true }
  - type: textarea
    id: proposal
    attributes:
      label: Proposed solution
    validations: { required: true }
  - type: textarea
    id: alternatives
    attributes:
      label: Alternatives considered
  - type: dropdown
    id: scope
    attributes:
      label: Component
      options: [parsers, chunkers, embedders, sinks, storage, pipeline, cli, docs, other]
```

### `.github/ISSUE_TEMPLATE/config.yml`

```yaml
blank_issues_enabled: false
contact_links:
  - name: 💬 Discussion / Question
    url: https://github.com/lake4rag/lake4rag/discussions
    about: For questions, use Discussions, not Issues.
  - name: 🔒 Security Issue
    url: https://github.com/lake4rag/lake4rag/security/advisories/new
    about: Report security vulnerabilities privately.
```

### `.github/PULL_REQUEST_TEMPLATE.md`

```markdown
## What does this PR do?

<!-- 1-3 sentence summary. Link the relevant issue: "Closes #123". -->

## Why?

<!-- Motivation / context. -->

## How was it tested?

<!-- Unit tests added? Integration tests? Manual repro steps? -->

## Checklist

- [ ] My commits are signed off (`git commit -s`) per [DCO](../CONTRIBUTING.md#dco)
- [ ] I added or updated tests
- [ ] I updated documentation (`docs/**`) where relevant
- [ ] I added a `CHANGELOG.md` entry under `## [Unreleased]`
- [ ] CI is green
```

---

## 10. `FUNDING.yml`

```yaml
# .github/FUNDING.yml
github: [lake4rag]
open_collective: lake4rag
ko_fi: lake4rag
custom: ["https://lake4rag.dev/sponsor"]
```

---

## 11. `dependabot.yml`

```yaml
version: 2
updates:
  - package-ecosystem: pip
    directory: "/"
    schedule: { interval: weekly, day: monday, time: "06:00", timezone: "UTC" }
    open-pull-requests-limit: 10
    groups:
      python-deps:
        patterns: ["*"]
        exclude-patterns: ["polars", "deltalake", "pyarrow"]
      core-stack:
        patterns: ["polars", "deltalake", "pyarrow"]
    labels: ["dependencies"]
    commit-message: { prefix: "chore(deps)", include: "scope" }

  - package-ecosystem: github-actions
    directory: "/"
    schedule: { interval: weekly }
    labels: ["ci", "dependencies"]
    commit-message: { prefix: "chore(ci)" }
```

---

## 12. `CODEOWNERS`

```
# Lines beginning with '#' are comments.
# Order matters; the LAST matching pattern wins.

*                          @lake4rag/maintainers

src/lake4rag/sinks/        @lake4rag/sinks-team
src/lake4rag/embedder/     @lake4rag/embedders-team
src/lake4rag/parsers/      @lake4rag/parsers-team
docs/                      @lake4rag/docs-team

.github/                   @lake4rag/admins
LICENSE NOTICE             @lake4rag/admins
```

---

## 13. `.editorconfig`

```ini
root = true

[*]
charset = utf-8
end_of_line = lf
insert_final_newline = true
trim_trailing_whitespace = true

[*.{py,toml,yaml,yml,md}]
indent_style = space
indent_size = 4

[*.{yaml,yml,md}]
indent_size = 2

[Makefile]
indent_style = tab
```

---

## 14. `.pre-commit-config.yaml`

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.6.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-toml
      - id: check-added-large-files
        args: ["--maxkb=512"]
      - id: check-merge-conflict
      - id: detect-private-key

  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.10
    hooks:
      - id: ruff
        args: [--fix, --exit-non-zero-on-fix]
      - id: ruff-format

  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.10.0
    hooks:
      - id: mypy
        additional_dependencies: [pydantic, types-PyYAML]
        files: ^src/

  - repo: https://github.com/apache/skywalking-eyes
    rev: v0.6.0
    hooks:
      - id: license-eye-header
        args: ["--config", ".licenserc.yaml", "fix"]

  - repo: https://github.com/compilerla/conventional-pre-commit
    rev: v3.4.0
    hooks:
      - id: conventional-pre-commit
        stages: [commit-msg]
        args: []
```

---

## 15. `GOVERNANCE.md` (Optional, Recommended)

A short governance file dramatically increases enterprise trust. Lake4Rag at
v0.x can use this minimal "BDFL-leaning" model and graduate to ASF-style
PMC-by-merit later.

```markdown
# Governance

Lake4Rag follows a lightweight maintainer-led model.

## Roles

| Role        | Powers                                                              | Becomes one by                                |
| ----------- | ------------------------------------------------------------------- | --------------------------------------------- |
| Contributor | Open issues, send PRs                                               | Sending a useful PR                           |
| Reviewer    | Review PRs in their area; request changes                           | 5+ merged PRs + maintainer nomination         |
| Maintainer  | Merge rights, release rights, design authority                      | Reviewer + 6mo activity + lazy-consensus vote |

## Decision Making

- Day-to-day: **lazy consensus** — silence after 72h on the PR / discussion = approval.
- Significant API changes: documented as a Lake4Rag Enhancement Proposal (LEP)
  in `docs/leps/` and merged after explicit `+1` from at least 2 maintainers
  and no `-1`.
- Releases: any maintainer can cut a patch; minor/major needs a `+1` from one
  other maintainer.

## Conflict Resolution

Disagreements are resolved on the public PR / Discussion. If consensus cannot
be reached, the maintainers vote (simple majority); ties default to the
status quo.
```

---

## Sources

- src/ vs flat layout — <https://packaging.python.org/discussions/src-layout-vs-flat-layout>
- pyproject.toml spec — <https://packaging.python.org/specifications/pyproject-toml>
- PEP 621 — <https://peps.python.org/pep-0621/>
- Real Python on pyproject.toml — <https://realpython.com/python-pyproject-toml/>
- Hatch — <https://hatch.pypa.io/>
- Keep a Changelog 1.1 — <https://keepachangelog.com/en/1.1.0/>
- Contributor Covenant 2.1 — <https://www.contributor-covenant.org/version/2/1/code_of_conduct/>
- GitHub community-health files — <https://docs.github.com/en/communities>
- Conventional Commits — <https://www.conventionalcommits.org/>
