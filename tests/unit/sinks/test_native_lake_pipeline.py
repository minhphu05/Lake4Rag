# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0
"""End-to-end NativeLakeSink tests against a real local Delta Lake.

These probe the full happy path: pipeline ingests files, embeds them
into Gold, NativeLakeSink reads Gold and answers ``pipeline.search()``
queries -- all without any external vector database.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

deltalake = pytest.importorskip("deltalake")

from lake4rag import RAGPipeline
from lake4rag.embedder import MockEmbedder
from lake4rag.parsers import SimpleTextParser
from lake4rag.processors import PolarsProcessor
from lake4rag.sinks import NativeLakeSink
from lake4rag.storage import DeltaLakeStorage, StorageLayer


def _build_pipeline(tmp_path: Path, sink: NativeLakeSink) -> RAGPipeline:
    return (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_embedder(MockEmbedder(dim=32))
        .with_sink(sink)
    )


def _seed_corpus(root: Path, payloads: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, body in payloads.items():
        (root / name).write_text(body, encoding="utf-8")


# ---------------------------------------------------------------------------
# Pipeline auto-injects storage into NativeLakeSink
# ---------------------------------------------------------------------------
def test_with_sink_injects_storage(tmp_path: Path):
    sink = NativeLakeSink(engine="brute_force")
    pipe = _build_pipeline(tmp_path, sink)
    assert sink.storage is pipe.storage
    assert isinstance(sink.storage, DeltaLakeStorage)


# ---------------------------------------------------------------------------
# Full pipeline.run -> pipeline.search
# ---------------------------------------------------------------------------
def test_end_to_end_search_returns_relevant_chunk(tmp_path: Path):
    notes = tmp_path / "notes"
    _seed_corpus(
        notes,
        {
            "policy.txt": "Refunds are accepted within 30 days of purchase.\n" * 6,
            "shipping.txt": "Standard shipping takes 3 to 5 business days.\n" * 6,
            "privacy.txt": "We do not sell personal data to third parties.\n" * 6,
        },
    )

    sink = NativeLakeSink(engine="brute_force")
    pipe = _build_pipeline(tmp_path, sink)
    report = pipe.run_incremental_sync(source=str(notes))
    assert report.embedded_chunks > 0

    # MockEmbedder is hash-based (no semantic similarity) -- the only
    # query guaranteed to retrieve a specific chunk is the exact chunk
    # text itself. Pull the policy chunk from Gold and search with it.
    gold = pipe.storage.read(StorageLayer.GOLD)
    policy_chunks = [r for r in gold.iter_rows(named=True) if "Refunds" in r["text"]]
    assert policy_chunks, "expected at least one chunk containing 'Refunds'"
    policy_text = policy_chunks[0]["text"]

    hits = pipe.search(policy_text, top_k=3)
    assert hits.height >= 1
    assert "Refunds" in hits["text"][0]


def test_search_with_metadata_filter(tmp_path: Path):
    """The pipeline propagates the user's filter dict to the sink."""
    notes = tmp_path / "notes"
    _seed_corpus(
        notes,
        {
            "hr.txt": "Annual leave policy for HR department.\n" * 4,
            "eng.txt": "Engineering on-call rotation policy.\n" * 4,
        },
    )

    sink = NativeLakeSink(engine="brute_force")
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))

    # No filter: both docs eligible.
    all_hits = pipe.search("policy", top_k=5)
    doc_ids = set(all_hits["doc_id"].to_list())
    assert len(doc_ids) >= 1

    # With filter on doc_id: only the matching doc returns.
    target = next(d for d in all_hits["doc_id"].to_list() if "hr.txt" in d)
    filtered = pipe.search("policy", top_k=5, filter={"doc_id": target})
    assert all(d == target for d in filtered["doc_id"].to_list())


def test_incremental_sync_then_search(tmp_path: Path):
    """After adding a new file, search returns chunks from it."""
    notes = tmp_path / "notes"
    _seed_corpus(notes, {"a.txt": "alpha content alpha alpha\n" * 5})

    sink = NativeLakeSink(engine="brute_force")
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))

    (notes / "b.txt").write_text("brand new beta content!\n" * 5, encoding="utf-8")
    pipe.run_incremental_sync(source=str(notes))

    hits = pipe.search("brand new beta content", top_k=3)
    assert hits.height >= 1
    assert any("brand new beta" in t for t in hits["text"].to_list())


def test_pipeline_search_rejects_string_without_embedder(tmp_path: Path):
    """If only a vector is supplied no embedder is needed."""
    sink = NativeLakeSink(engine="brute_force")
    pipe = (
        RAGPipeline(storage_uri=f"file://{(tmp_path / 'lake').as_posix()}")
        .with_parser(SimpleTextParser())
        .with_processor(PolarsProcessor(chunk_size=128, chunk_overlap=16))
        .with_sink(sink)
    )
    # No embedder configured.
    with pytest.raises(RuntimeError, match="embedder"):
        pipe.search("hello", top_k=1)

    # But a pre-computed vector works without an embedder (sink is empty so 0 hits).
    hits = pipe.search([0.0] * 32, top_k=1)
    assert hits.is_empty()


def test_pipeline_search_named_sink_selection(tmp_path: Path):
    sink_a = NativeLakeSink(engine="brute_force")
    sink_a.name = "fast"

    pipe = _build_pipeline(tmp_path, sink_a)
    pipe.run_incremental_sync(source=str(tmp_path))

    # Use sink lookup by name (returns empty since nothing was ingested above
    # but we just verify the lookup path).
    pipe.search("anything", top_k=1, sink="fast")

    with pytest.raises(ValueError, match="No sink named"):
        pipe.search("anything", top_k=1, sink="unknown-sink")


# ---------------------------------------------------------------------------
# Shadow Indexing: NativeLakeSink writes its index next to Gold parquet files
# ---------------------------------------------------------------------------
def test_shadow_index_persists_brute_force(tmp_path: Path):
    notes = tmp_path / "notes"
    _seed_corpus(notes, {"a.txt": "content alpha\n" * 8, "b.txt": "content beta\n" * 8})

    sink = NativeLakeSink(engine="brute_force", persist_index=True)
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))
    pipe.search("alpha", top_k=1)  # triggers fit + persist

    index_dir = tmp_path / "lake" / "_index"
    assert index_dir.exists()
    files = list(index_dir.iterdir())
    assert any(f.suffix == ".npz" for f in files), f"expected .npz Shadow Index in {files}"

    # Manifest is also written.
    manifests = [f for f in files if f.name.startswith("manifest_")]
    assert manifests
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["engine"] == "brute_force"
    assert manifest["n_vectors"] >= 1


def test_shadow_index_cold_start_loads_persisted(tmp_path: Path):
    """A fresh NativeLakeSink instance reuses the on-disk Shadow Index
    instead of rebuilding from Gold."""
    notes = tmp_path / "notes"
    _seed_corpus(notes, {"a.txt": "content alpha\n" * 8})

    # Run 1: warm pipeline + persist index.
    sink1 = NativeLakeSink(engine="brute_force", persist_index=True)
    pipe1 = _build_pipeline(tmp_path, sink1)
    pipe1.run_incremental_sync(source=str(notes))
    pipe1.search("alpha", top_k=1)
    sink1.close()

    # Run 2: brand-new sink, same lake. Should load the persisted index.
    sink2 = NativeLakeSink(engine="brute_force", persist_index=True)
    storage2 = DeltaLakeStorage(f"file://{(tmp_path / 'lake').as_posix()}")
    sink2.set_storage(storage2)

    # Read Gold version and call search -- internally this should detect
    # the persisted Shadow Index and skip the rebuild.
    hits = sink2.search([0.5] * 32, k=1)
    assert hits.height == 1


# ---------------------------------------------------------------------------
# Cascading deletes propagate from Gold into the sink
# ---------------------------------------------------------------------------
def test_changed_doc_invalidates_sink_index(tmp_path: Path):
    notes = tmp_path / "notes"
    _seed_corpus(notes, {"a.txt": "old content here\n" * 5})
    sink = NativeLakeSink(engine="brute_force")
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))

    initial = pipe.search("old content here", top_k=1)
    assert initial.height >= 1

    # Re-write the file with totally different content.
    (notes / "a.txt").write_text("brand new replacement story\n" * 5, encoding="utf-8")
    pipe.run_incremental_sync(source=str(notes))

    new_hits = pipe.search("brand new replacement story", top_k=1)
    assert new_hits.height >= 1
    assert "brand new replacement" in new_hits["text"][0]


# ---------------------------------------------------------------------------
# Pipeline + NativeLakeSink + HNSW (when usearch installed)
# ---------------------------------------------------------------------------
usearch = pytest.importorskip("usearch")


def test_hnsw_engine_in_pipeline(tmp_path: Path):
    notes = tmp_path / "notes"
    _seed_corpus(
        notes,
        {f"d{i}.txt": f"document number {i} body content\n" * 5 for i in range(20)},
    )

    sink = NativeLakeSink(
        engine="hnsw",
        m=8,
        ef_construction=64,
        ef_search=64,
        persist_index=True,
    )
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))

    hits = pipe.search("document number 7 body content", top_k=3)
    assert hits.height >= 1


def test_hnsw_shadow_index_written(tmp_path: Path):
    notes = tmp_path / "notes"
    _seed_corpus(
        notes,
        {f"d{i}.txt": f"chunk {i} content\n" * 4 for i in range(8)},
    )

    sink = NativeLakeSink(engine="hnsw", m=8, ef_construction=32, ef_search=16, persist_index=True)
    pipe = _build_pipeline(tmp_path, sink)
    pipe.run_incremental_sync(source=str(notes))
    pipe.search("chunk content", top_k=1)

    index_dir = tmp_path / "lake" / "_index"
    assert any(f.suffix == ".usearch" for f in index_dir.iterdir())
