# Lake4Rag developer Makefile.
#
# Run `make help` to see the targets. Cross-platform Python lives in
# `PYTHON` (override with `make PYTHON=python3.12 test`).

PYTHON       ?= python
PIP          ?= $(PYTHON) -m pip
PYTEST       ?= $(PYTHON) -m pytest
RUFF         ?= $(PYTHON) -m ruff
MYPY         ?= $(PYTHON) -m mypy
BUILD        ?= $(PYTHON) -m build
TWINE        ?= $(PYTHON) -m twine
MKDOCS       ?= $(PYTHON) -m mkdocs
PRE_COMMIT   ?= pre-commit

.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
.PHONY: install
install:  ## Install package + dev + docs extras (editable).
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,docs,pdf,tokenizers]"

.PHONY: install-all
install-all:  ## Install package with EVERY optional extra (heavy).
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,docs,all,native_lake,universal,sentencers]"

.PHONY: hooks
hooks:  ## Install pre-commit hooks into .git/hooks.
	$(PRE_COMMIT) install
	$(PRE_COMMIT) install --hook-type commit-msg

# ---------------------------------------------------------------------------
# Lint / format / type-check
# ---------------------------------------------------------------------------
.PHONY: lint
lint:  ## Ruff lint (no autofix).
	$(RUFF) check .

.PHONY: format
format:  ## Ruff autofix + format.
	$(RUFF) check . --fix
	$(RUFF) format .

.PHONY: format-check
format-check:  ## Ruff format --check (CI-style).
	$(RUFF) format --check .

.PHONY: type
type:  ## Mypy on src/.
	$(MYPY) src/lake4rag

.PHONY: check
check: lint format-check type  ## Run lint + format-check + type-check.

.PHONY: pre-commit
pre-commit:  ## Run all pre-commit hooks on every file.
	$(PRE_COMMIT) run --all-files

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
.PHONY: test
test:  ## Run the unit-test suite (skip integration tests).
	$(PYTEST) -m "not integration" -v

.PHONY: test-fast
test-fast:  ## Run the unit-test suite without slow tests.
	$(PYTEST) -m "not integration and not slow" -v

.PHONY: test-cov
test-cov:  ## Run unit tests + coverage (HTML + terminal).
	$(PYTEST) -m "not integration" \
		--cov=lake4rag --cov-branch \
		--cov-report=term-missing --cov-report=html --cov-report=xml

.PHONY: test-all
test-all:  ## Run EVERY test, including integration + slow.
	$(PYTEST) -v

# ---------------------------------------------------------------------------
# Build / publish
# ---------------------------------------------------------------------------
.PHONY: clean
clean:  ## Remove build / coverage / cache artefacts.
	rm -rf build dist *.egg-info site _site htmlcov .coverage coverage.xml junit.xml .pytest_cache .ruff_cache .mypy_cache .hypothesis

.PHONY: build
build: clean  ## Build sdist + wheel into dist/.
	$(BUILD)

.PHONY: build-check
build-check: build  ## Build then twine-check the artefacts.
	$(TWINE) check --strict dist/*

.PHONY: smoke-install
smoke-install: build  ## Install the freshly built wheel into a tmp venv and import it.
	$(PYTHON) -m venv .smoke
	.smoke/bin/pip install --upgrade pip
	.smoke/bin/pip install dist/*.whl
	.smoke/bin/python -c "import lake4rag; print('lake4rag', lake4rag.__version__)"
	rm -rf .smoke

.PHONY: publish-test
publish-test: build-check  ## Publish to TestPyPI (requires `twine` token or trusted publisher).
	$(TWINE) upload --repository testpypi dist/*

.PHONY: publish
publish: build-check  ## Publish to PyPI (use the GitHub Release flow in production).
	$(TWINE) upload dist/*

# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------
.PHONY: docs
docs:  ## Build the MkDocs site to ./site (strict).
	$(MKDOCS) build --strict

.PHONY: docs-serve
docs-serve:  ## Serve the docs locally with live reload at http://127.0.0.1:8000.
	$(MKDOCS) serve

# ---------------------------------------------------------------------------
# Release helper -- bump version in two files, commit, tag.
#
# Usage:   make release VERSION=0.3.0
# ---------------------------------------------------------------------------
.PHONY: release
release:  ## Bump version in _version.py + CHANGELOG, commit, tag.
	@test -n "$(VERSION)" || (echo "ERROR: set VERSION=x.y.z" && exit 1)
	@echo ">> Bumping to v$(VERSION)"
	@$(PYTHON) -c "import re,pathlib; p=pathlib.Path('src/lake4rag/_version.py'); s=p.read_text(); p.write_text(re.sub(r'__version__: str = \"[^\"]+\"', '__version__: str = \"$(VERSION)\"', s))"
	@$(PYTHON) -c "import re,pathlib; p=pathlib.Path('CITATION.cff'); s=p.read_text(); p.write_text(re.sub(r'^version: .*$$', 'version: \"$(VERSION)\"', s, flags=re.MULTILINE))"
	@echo ">> Updated src/lake4rag/_version.py + CITATION.cff"
	@echo ">> Next: edit CHANGELOG.md, then:"
	@echo "       git add -A && git commit -m 'release: v$(VERSION)'"
	@echo "       git tag v$(VERSION) && git push --tags"
	@echo "       Then on GitHub: draft a release from tag v$(VERSION) and publish."

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
.PHONY: help
help:  ## Print this help.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST) | sort
