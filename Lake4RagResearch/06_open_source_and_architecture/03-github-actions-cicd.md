# GitHub Actions CI/CD — Production Pipeline for Lake4Rag

> **Verdict:** Use **uv** (with caching), the **`actions/setup-python`** matrix
> across Python 3.10–3.13 × Ubuntu/macOS/Windows, **Ruff** for lint+format,
> **mypy** for types, **pytest** with `pytest-cov`, **Codecov** upload, and
> **PyPI Trusted Publishing** (OIDC, no API tokens). Add **CodeQL** for
> security scanning and **Release Drafter** for auto-changelogs.

---

## 1. Test Matrix Strategy

| Dimension      | Values                                                |
| -------------- | ----------------------------------------------------- |
| Python         | `3.10`, `3.11`, `3.12`, `3.13`                        |
| OS             | `ubuntu-latest`, `macos-latest`, `windows-latest`     |
| Test scope     | unit (always), integration (Linux only), full (cron)  |
| Total cells    | `4 × 3 = 12`, with selective exclusions               |

**Reduction tactics:**

- macOS + Windows run **only the latest two Python versions** to save minutes.
- Integration tests (testcontainers / Docker) run on **Linux only** — Docker
  runners on macOS / Windows in GitHub Actions are slow and flaky.

---

## 2. `.github/workflows/test.yml` — PR + Push CI

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch: {}

# Cancel in-progress runs for the same PR
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

permissions:
  contents: read

jobs:
  # ---------------------------------------------------------------------------
  # Job 1: lint + format + types — runs once on Linux + 3.12 (fast feedback)
  # ---------------------------------------------------------------------------
  quality:
    name: Lint & Type
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true
          cache-dependency-glob: "uv.lock"

      - name: Set up Python 3.12
        run: uv python install 3.12

      - name: Install dev dependencies
        run: uv sync --frozen --all-extras --dev

      - name: Ruff lint
        run: uv run ruff check . --output-format=github

      - name: Ruff format (check)
        run: uv run ruff format --check .

      - name: Mypy
        run: uv run mypy src

      - name: License headers
        uses: apache/skywalking-eyes/header@v0.6.0
        with:
          config: .licenserc.yaml
          mode: check

  # ---------------------------------------------------------------------------
  # Job 2: unit tests across the matrix
  # ---------------------------------------------------------------------------
  test:
    name: Test (${{ matrix.os }} / Py ${{ matrix.python-version }})
    runs-on: ${{ matrix.os }}
    needs: quality
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest, windows-latest]
        python-version: ["3.10", "3.11", "3.12", "3.13"]
        # Save runner minutes: macOS/Windows only on latest two versions
        exclude:
          - { os: macos-latest,   python-version: "3.10" }
          - { os: macos-latest,   python-version: "3.11" }
          - { os: windows-latest, python-version: "3.10" }
          - { os: windows-latest, python-version: "3.11" }

    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true
          cache-dependency-glob: "uv.lock"

      - name: Set up Python ${{ matrix.python-version }}
        run: uv python install ${{ matrix.python-version }}

      - name: Sync deps
        run: uv sync --frozen --extra dev --extra openai --extra pgvector --extra qdrant

      - name: Run unit tests with coverage
        run: |
          uv run pytest tests/unit \
            -v --tb=short \
            --cov=src/lake4rag \
            --cov-branch \
            --cov-report=xml \
            --cov-report=term-missing:skip-covered \
            -m "not integration and not cloud"

      - name: Upload coverage to Codecov (Linux + 3.12 only)
        if: matrix.os == 'ubuntu-latest' && matrix.python-version == '3.12'
        uses: codecov/codecov-action@v4
        with:
          files: ./coverage.xml
          fail_ci_if_error: false
          token: ${{ secrets.CODECOV_TOKEN }}

  # ---------------------------------------------------------------------------
  # Job 3: integration tests with real services (Linux only, testcontainers)
  # ---------------------------------------------------------------------------
  integration:
    name: Integration (testcontainers)
    runs-on: ubuntu-latest
    needs: quality
    if: github.event_name == 'pull_request' || github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with: { enable-cache: true, cache-dependency-glob: "uv.lock" }

      - name: Set up Python 3.12
        run: uv python install 3.12

      - name: Sync deps (with all extras for integration coverage)
        run: uv sync --frozen --all-extras --dev

      - name: Run integration suite
        run: |
          uv run pytest tests/integration \
            -v --tb=short \
            -m integration \
            --maxfail=3
        env:
          # testcontainers respects DOCKER_HOST automatically on GH runners
          TESTCONTAINERS_RYUK_DISABLED: "true"

  # ---------------------------------------------------------------------------
  # Job 4: build a wheel + sdist and verify it imports cleanly
  # ---------------------------------------------------------------------------
  build:
    name: Build distribution
    runs-on: ubuntu-latest
    needs: [test]
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }   # hatch-vcs needs full history for tags

      - name: Install uv
        uses: astral-sh/setup-uv@v3

      - run: uv python install 3.12
      - run: uv build

      - name: Verify wheel installs and imports
        run: |
          uv run --isolated --no-project --with dist/lake4rag-*.whl \
            python -c "import lake4rag; print(lake4rag.__version__)"

      - name: Verify sdist installs and imports
        run: |
          uv run --isolated --no-project --with dist/lake4rag-*.tar.gz \
            python -c "import lake4rag; print(lake4rag.__version__)"

      - name: Upload artifacts
        uses: actions/upload-artifact@v4
        with:
          name: dist
          path: dist/
          retention-days: 7
```

> Sources:
> - GitHub Actions for Python — <https://docs.github.com/actions/guides/building-and-testing-python>
> - Astral `setup-uv` — <https://github.com/astral-sh/setup-uv>

---

## 3. `.github/workflows/publish.yml` — PyPI on Tag (Trusted Publishing, OIDC)

PyPI **Trusted Publishing** uses OpenID Connect to mint short-lived (15 min)
tokens — **no API key in GitHub secrets**. This is the modern best practice
since 2023 and is recommended by the PyPA.

### One-time setup on PyPI

1. Register a "pending publisher" at <https://pypi.org/manage/account/publishing/>:
   - Project name: `lake4rag`
   - Owner: `lake4rag`
   - Repository: `lake4rag`
   - Workflow filename: `publish.yml`
   - Environment name: `pypi`
2. In GitHub repo settings → Environments → create `pypi` (and `testpypi`)
   environments. Add a **required reviewer** rule on `pypi` so a human
   approves every prod release.

### `publish.yml`

```yaml
name: Publish to PyPI

on:
  push:
    tags: ["v*.*.*"]            # triggers on v0.2.0, v1.0.0, v1.0.0-rc.1
  workflow_dispatch: {}

permissions:
  contents: read

jobs:
  build:
    name: Build distribution
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }

      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.12
      - run: uv build

      - uses: actions/upload-artifact@v4
        with:
          name: dist
          path: dist/

  publish-testpypi:
    name: Publish to TestPyPI (RC tags)
    runs-on: ubuntu-latest
    needs: build
    if: contains(github.ref, '-rc') || contains(github.ref, '-alpha') || contains(github.ref, '-beta')
    environment:
      name: testpypi
      url: https://test.pypi.org/p/lake4rag
    permissions:
      id-token: write          # mandatory for trusted publishing
    steps:
      - uses: actions/download-artifact@v4
        with: { name: dist, path: dist/ }
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          repository-url: https://test.pypi.org/legacy/

  publish-pypi:
    name: Publish to PyPI (stable tags)
    runs-on: ubuntu-latest
    needs: build
    if: "!contains(github.ref, '-rc') && !contains(github.ref, '-alpha') && !contains(github.ref, '-beta')"
    environment:
      name: pypi
      url: https://pypi.org/p/lake4rag
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v4
        with: { name: dist, path: dist/ }

      - name: Verify version matches tag
        run: |
          TAG_VERSION="${GITHUB_REF_NAME#v}"
          PKG_VERSION=$(ls dist/lake4rag-*.tar.gz | sed -E 's/.*lake4rag-(.+)\.tar\.gz/\1/')
          [ "$TAG_VERSION" = "$PKG_VERSION" ] || \
            (echo "Tag $TAG_VERSION != package $PKG_VERSION" && exit 1)

      - uses: pypa/gh-action-pypi-publish@release/v1

  github-release:
    name: Create GitHub Release
    runs-on: ubuntu-latest
    needs: [publish-pypi]
    permissions:
      contents: write
    steps:
      - uses: actions/checkout@v4
      - uses: actions/download-artifact@v4
        with: { name: dist, path: dist/ }
      - uses: softprops/action-gh-release@v2
        with:
          files: dist/*
          generate_release_notes: true
          prerelease: ${{ contains(github.ref, '-rc') || contains(github.ref, '-alpha') || contains(github.ref, '-beta') }}
```

> Sources:
> - PyPI Trusted Publishing — <https://docs.pypi.org/trusted-publishers/>
> - GitHub Docs OIDC for PyPI — <https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-pypi>
> - PyPA `gh-action-pypi-publish` — <https://github.com/pypa/gh-action-pypi-publish>

---

## 4. `.github/workflows/docs.yml` — MkDocs Material → GH Pages

Versioned docs via [`mike`](https://github.com/jimporter/mike) so users can
browse `latest`, `dev`, `v0.1`, `v0.2`, etc.

```yaml
name: Docs

on:
  push:
    branches: [main]
    tags: ["v*.*.*"]
  pull_request:
    paths:
      - "docs/**"
      - "mkdocs.yml"
      - "src/lake4rag/**"
      - ".github/workflows/docs.yml"

permissions:
  contents: write
  pages: write
  id-token: write

concurrency:
  group: docs
  cancel-in-progress: true

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }

      - name: Configure git for mike
        run: |
          git config --global user.name 'github-actions[bot]'
          git config --global user.email 'github-actions[bot]@users.noreply.github.com'

      - uses: astral-sh/setup-uv@v3
        with: { enable-cache: true }

      - run: uv python install 3.12
      - run: uv sync --frozen --extra docs

      # PR builds: just verify the site builds (strict mode)
      - if: github.event_name == 'pull_request'
        run: uv run mkdocs build --strict

      # main branch: deploy as 'dev'
      - if: github.event_name == 'push' && github.ref == 'refs/heads/main'
        run: uv run mike deploy --push --update-aliases dev

      # tagged release: deploy as v0.X and update 'latest' alias
      - if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')
        run: |
          VERSION="${GITHUB_REF_NAME#v}"
          MAJOR_MINOR="$(echo $VERSION | cut -d. -f1-2)"
          uv run mike deploy --push --update-aliases "$MAJOR_MINOR" latest
          uv run mike set-default --push latest
```

> Source: <https://github.com/jimporter/mike>

---

## 5. `.github/workflows/codeql.yml` — Security Scanning

```yaml
name: CodeQL

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  schedule:
    - cron: "23 6 * * 1"        # weekly Monday 06:23 UTC

permissions:
  actions: read
  contents: read
  security-events: write

jobs:
  analyze:
    name: Analyze (${{ matrix.language }})
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        language: [python]
    steps:
      - uses: actions/checkout@v4
      - uses: github/codeql-action/init@v3
        with:
          languages: ${{ matrix.language }}
          queries: security-extended,security-and-quality
      - uses: github/codeql-action/analyze@v3
        with:
          category: "/language:${{ matrix.language }}"
```

---

## 6. `.github/workflows/security.yml` — Bandit + pip-audit + Safety

```yaml
name: Security

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  schedule:
    - cron: "0 8 * * 1"         # weekly Monday 08:00 UTC

permissions:
  contents: read
  security-events: write

jobs:
  bandit:
    name: Bandit (SAST)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.12
      - run: uv tool run bandit -r src -lll -f sarif -o bandit.sarif || true
      - uses: github/codeql-action/upload-sarif@v3
        with:
          sarif_file: bandit.sarif
          category: bandit

  pip-audit:
    name: pip-audit (CVE check on deps)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.12
      - run: uv sync --frozen --all-extras
      - run: uv run pip-audit --strict
```

---

## 7. `.github/workflows/release-drafter.yml`

Auto-generates the next release notes by reading merged PRs and grouping
them by Conventional Commit prefix.

```yaml
name: Release Drafter

on:
  push:
    branches: [main]
  pull_request:
    types: [opened, reopened, synchronize, edited]

permissions:
  contents: write
  pull-requests: write

jobs:
  draft:
    runs-on: ubuntu-latest
    steps:
      - uses: release-drafter/release-drafter@v6
        env: { GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }} }
```

### `.github/release-drafter.yml`

```yaml
name-template: 'v$RESOLVED_VERSION'
tag-template:  'v$RESOLVED_VERSION'

categories:
  - { title: '✨ Features',      labels: ['enhancement', 'feat'] }
  - { title: '🐛 Bug Fixes',     labels: ['bug', 'fix'] }
  - { title: '⚡ Performance',   labels: ['perf'] }
  - { title: '📚 Documentation', labels: ['docs'] }
  - { title: '🔧 Maintenance',   labels: ['chore', 'refactor', 'ci'] }
  - { title: '🔐 Security',      labels: ['security'] }
  - { title: '⚠️  Breaking Changes', labels: ['breaking'] }

change-template: '- $TITLE (#$NUMBER) @$AUTHOR'
change-title-escapes: '\<*_&'

version-resolver:
  major: { labels: ['breaking', 'major'] }
  minor: { labels: ['feat', 'enhancement', 'minor'] }
  patch: { labels: ['fix', 'bug', 'chore', 'docs', 'patch'] }
  default: patch

template: |
  ## What's Changed

  $CHANGES

  **Full changelog:** https://github.com/$OWNER/$REPOSITORY/compare/$PREVIOUS_TAG...v$RESOLVED_VERSION

autolabeler:
  - { label: 'feat',     title: ['/^feat(\(.+\))?:/'] }
  - { label: 'fix',      title: ['/^fix(\(.+\))?:/'] }
  - { label: 'perf',     title: ['/^perf(\(.+\))?:/'] }
  - { label: 'docs',     title: ['/^docs(\(.+\))?:/'] }
  - { label: 'chore',    title: ['/^chore(\(.+\))?:/'] }
  - { label: 'refactor', title: ['/^refactor(\(.+\))?:/'] }
  - { label: 'breaking', title: ['/^[a-z]+(\(.+\))?!:/'] }
```

---

## 8. `.pre-commit-config.yaml` — Mirrors the CI Quality Job

Identical to the file shown in `02-github-project-structure.md`. The
contract is: **if pre-commit passes locally, CI's `quality` job passes**.
This eliminates "fixed lint" follow-up commits.

---

## 9. Codecov Configuration — `codecov.yml`

```yaml
coverage:
  precision: 1
  round: down
  range: "70...90"
  status:
    project:
      default:
        target: 85%
        threshold: 1%
    patch:
      default:
        target: 80%

ignore:
  - "tests/**"
  - "src/lake4rag/cli.py"
  - "src/lake4rag/_version.py"

comment:
  layout: "header, diff, flags, components"
  behavior: default
  require_changes: true

component_management:
  default_rules:
    statuses:
      - { type: project, target: auto, threshold: 1% }
  individual_components:
    - component_id: parsers
      paths: ["src/lake4rag/parsers/**"]
    - component_id: chunkers
      paths: ["src/lake4rag/chunkers/**"]
    - component_id: embedders
      paths: ["src/lake4rag/embedder/**"]
    - component_id: sinks
      paths: ["src/lake4rag/sinks/**"]
    - component_id: storage
      paths: ["src/lake4rag/storage/**"]
```

---

## 10. Why uv in CI Instead of pip?

| Metric                       | pip + venv             | uv                                |
| ---------------------------- | ---------------------- | --------------------------------- |
| Cold install (lake4rag dev)  | ~45 s                  | **~3 s**                          |
| Cached install               | ~12 s                  | **~0.6 s**                        |
| Lockfile resolution          | pip-tools, separate    | **built-in `uv lock`**            |
| Cross-platform lock          | painful                | **deterministic markers**         |
| Python install in CI         | `actions/setup-python` | **`uv python install`** (faster)  |

For a 12-cell matrix, that's roughly **8 minutes saved per CI run** — over
a project's lifetime, hundreds of CI hours.

> Source: <https://docs.astral.sh/uv/guides/integration/github/>

---

## 11. Workflow Permissions Hardening

Every workflow above declares **least-privilege `permissions`**. By default
GitHub gives `GITHUB_TOKEN` `contents: write` — too much. Always start with:

```yaml
permissions:
  contents: read
```

…and grant more **per-job** only when needed (`id-token: write` for OIDC,
`pages: write` for GH Pages, `security-events: write` for SARIF uploads).

---

## 12. Branch Protection (Set Once in Repo Settings)

For `main`:

- **Require a pull request before merging**
- **Require status checks to pass**:
  - `Lint & Type`
  - `Test (ubuntu-latest / Py 3.12)` (and at least one Windows + macOS cell)
  - `Integration (testcontainers)`
  - `CodeQL`
  - `DCO`
- **Require branches to be up to date**
- **Require signed commits** (optional but encouraged)
- **Restrict force-pushes**
- **Require linear history** (use squash-or-rebase, no merge commits)

---

## 13. Secrets Inventory

| Secret              | Used By                | Provisioned How                       |
| ------------------- | ---------------------- | ------------------------------------- |
| `CODECOV_TOKEN`     | `test.yml`             | Codecov repo settings                 |
| (none for PyPI!)    | `publish.yml` (OIDC)   | Trusted publishing on pypi.org        |
| (none for GH Pages) | `docs.yml`             | Built-in `GITHUB_TOKEN`               |
| `OPENAI_API_KEY`    | `integration` (cron)   | Repo secret, scoped to env `cloud`    |

---

## 14. Cost Awareness

GitHub Actions is **free** for public repos. For Lake4Rag's matrix
(12 cells × ~3 min each ≈ 36 minutes per push), this is well under any
limit. macOS minutes are billed at **10×** rate on private repos — only
worry if Lake4Rag becomes a private fork.

---

## Sources

- GitHub Actions for Python — <https://docs.github.com/actions/guides/building-and-testing-python>
- PyPI Trusted Publishing — <https://docs.pypi.org/trusted-publishers/>
- GitHub OIDC + PyPI — <https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-pypi>
- PyPA `gh-action-pypi-publish` — <https://github.com/pypa/gh-action-pypi-publish>
- Astral `setup-uv` — <https://github.com/astral-sh/setup-uv>
- uv in CI — <https://docs.astral.sh/uv/guides/integration/github/>
- CodeQL Action — <https://github.com/github/codeql-action>
- Release Drafter — <https://github.com/release-drafter/release-drafter>
- mike (versioned docs) — <https://github.com/jimporter/mike>
- Pre-commit — <https://pre-commit.com/>
- Codecov YAML — <https://docs.codecov.com/docs/codecov-yaml>
