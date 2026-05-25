# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""Smoke tests for the runnable examples in ``examples/``.

We split the examples into two buckets:

* **Self-contained** examples (no external services, no API keys) --
  we actually execute them in a subprocess and assert exit code 0.
* **External-service** examples (pgvector, MongoDB, Qdrant, ...) --
  we just import them and verify they parse cleanly. Running them
  without the corresponding services would (correctly) fail.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

# Examples that run without any external service.
SELF_CONTAINED = [
    "01_quickstart_local.py",
    "02_yaml_config.py",
    "03_custom_parser.py",
    "07_multi_sink_fanout.py",
    "08_native_lake_sink.py",
]

# Examples that need an external service (skip running, but still parse).
EXTERNAL = [
    "04_pgvector_sink.py",  # needs Postgres + Voyage
    "05_mongo_sink.py",  # needs MongoDB Atlas + OpenAI
    "06_qdrant_sink.py",  # needs Qdrant
]


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Every example MUST be importable without error (catches syntax + missing
# imports + obvious typos).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", SELF_CONTAINED + EXTERNAL)
def test_example_is_importable(name: str):
    path = EXAMPLES_DIR / name
    assert path.exists(), f"example {name} missing from examples/"
    # Don't actually exec at import time -- examples have an `if __name__`
    # guard. importlib will exec the module once; main() only runs on
    # `python <file>`. We just verify the import succeeds.
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as e:
        # External-service example -- missing optional deps is OK.
        if name in EXTERNAL:
            pytest.skip(f"{name} skipped: optional dep missing ({e})")
        raise


# ---------------------------------------------------------------------------
# Self-contained examples MUST run end-to-end without crashing.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", SELF_CONTAINED)
def test_self_contained_example_runs(name: str, tmp_path: Path):
    path = EXAMPLES_DIR / name
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    # Run with our venv's python.
    result = subprocess.run(
        [sys.executable, str(path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        cwd=tmp_path,  # examples write to /tmp; cwd doesn't matter much
    )
    if result.returncode != 0:
        pytest.fail(
            f"example {name} exited non-zero (rc={result.returncode}).\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
