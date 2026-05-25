# Repo guide for AI coding assistants

This file is read by AI assistants (Cursor, Claude Code, Codex CLI, ...) when working in the Lake4Rag repository. Keep it short and prescriptive.

## Project shape

```
Lake4Rag/
├── src/lake4rag/        # the package; everything is importable from here
├── tests/               # pytest tests; unit/ + integration/
├── docs/                # MkDocs Material site
├── examples/            # runnable, dependency-light examples
├── .github/workflows/   # CI/CD
├── pyproject.toml       # single source of truth for deps + tooling
└── README.md
```

## Dev loop

```bash
pip install -e ".[dev,all,docs]"
pre-commit install
pre-commit run --all-files
pytest -m "not integration"
mkdocs serve
```

## Hard rules (non-negotiable)

1. **Apache 2.0 license header** at the top of every `.py` file (use the snippet below). The pre-commit hook enforces this.

   ```python
   # Copyright 2026 Lake4Rag Authors
   # Licensed under the Apache License, Version 2.0 (the "License");
   # See LICENSE file in the project root.
   ```

2. **No row-by-row Python loops over Polars DataFrames** in performance-critical paths (`PolarsProcessor`, sinks' bulk paths). Use Polars expressions instead.

3. **Optional dependencies are imported inside the constructor**, not at module top-level, with a friendly `ImportError` message pointing at the right `lake4rag[<extra>]`. This keeps `import lake4rag` itself fast and free of heavy transitive deps.

4. **Public API is explicit**: every public class is re-exported from its package's `__init__.py` and listed in `__all__`. Optional sinks / parsers / embedders use PEP 562 `__getattr__` for lazy import.

5. **Schemas are stable**: never silently add columns to `BRONZE_SCHEMA`, `SILVER_SCHEMA`, or `GOLD_SCHEMA`. They are the contract with on-disk Delta tables and with downstream sinks.

6. **Docstrings**: Google style. They feed `mkdocstrings` into the API reference page.

7. **Conventional Commits** for PR titles (`feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`, `build`, `ci`).

## Testing rules

- Default test command: `pytest -m "not integration"`.
- Mark anything that needs Docker / the cloud as `@pytest.mark.integration`.
- Mark slow (>2s) tests as `@pytest.mark.slow`.
- Coverage threshold: 85% (enforced in CI).
- New `Sink` / `Parser` / `Embedder` ships with at least one unit test; integration tests are encouraged.

## When adding a new module

1. Create the file under `src/lake4rag/<area>/<module>.py` with the license header and Google-style docstrings.
2. Re-export the public class from `src/lake4rag/<area>/__init__.py` (lazy via `__getattr__` if it has heavy optional deps).
3. Add the optional dependency, if any, to the corresponding extra in `pyproject.toml`.
4. Add unit tests under `tests/unit/<area>/`.
5. Add a docs page under `docs/modules/` (or `docs/guides/` for tutorials).
6. Append a note to `CHANGELOG.md` under `## [Unreleased]`.

## When in doubt

- Re-read the relevant doc in `docs/`. It explains *why* the design is what it is.
- Prefer composition over inheritance for everything except `Base*` ABCs.
- Keep the framework slim. If a feature would balloon install size by >50 MB, it belongs in a user subclass or a separate `lake4rag-<x>` package, not in core.
