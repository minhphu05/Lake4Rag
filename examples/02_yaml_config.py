# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""02 - YAML-driven pipeline.

Loads `examples/configs/local_inmemory.yaml`, builds a pipeline from it,
and runs an incremental sync.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from lake4rag.config import PipelineConfig
from lake4rag.pipeline import RAGPipeline


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="lake4rag-yaml-"))
    notes = work / "notes"
    notes.mkdir()
    (notes / "hello.txt").write_text(
        "Lake4Rag treats your RAG corpus as a versioned data product.\n" * 10,
        encoding="utf-8",
    )

    cfg_path = Path(__file__).parent / "configs" / "local_inmemory.yaml"
    cfg = PipelineConfig.from_yaml(cfg_path)

    # Override the storage URI to the temp lake (so we don't touch /tmp/lake4rag-demo
    # of the previous example).
    cfg.storage.uri = f"file://{(work / 'lake').as_posix()}"

    pipeline = RAGPipeline.from_config(cfg)
    report = pipeline.run_incremental_sync(source=str(notes))
    print(report)

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
