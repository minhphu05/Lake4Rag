# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""High-level :class:`RAGPipeline` orchestrator.

The pipeline is the user-facing entry point for the Lake4Rag framework.
It wires together storage, ingestor, parser, processor, embedder, and
sink, and exposes a single :meth:`run_incremental_sync` method that:

1. Discovers source items via the ingestor.
2. Parses them into the canonical Bronze shape (BYOP).
3. ``MERGE`` s changed/new docs into Bronze.
4. Re-chunks only changed Bronze rows into Silver.
5. Embeds only Silver chunks not already in Gold.
6. Reads the Delta Change Data Feed of Gold since the last sink
   checkpoint and upserts/deletes accordingly.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from lake4rag.config import PipelineConfig
from lake4rag.embedder.base import BaseEmbedder
from lake4rag.ingestor.base import BaseIngestor, SourceItem
from lake4rag.ingestor.filesystem import FileSystemIngestor
from lake4rag.parsers.auto import AutoParser
from lake4rag.parsers.base import BaseParser
from lake4rag.processors.base import BaseProcessor
from lake4rag.processors.polars_processor import PolarsProcessor
from lake4rag.sinks.base import BaseSink
from lake4rag.storage.base import BaseStorage, StorageLayer
from lake4rag.storage.delta import DeltaLakeStorage
from lake4rag.storage.maintenance import (
    MaintenanceConfig,
    MaintenanceReport,
    MaintenanceRunner,
)
from lake4rag.storage.vector_optimization import VectorStorageConfig
from lake4rag.utils.hashing import stable_text_hash
from lake4rag.utils.logging import get_logger
from lake4rag.utils.schemas import BRONZE_SCHEMA, QUARANTINE_SCHEMA

logger = get_logger(__name__)


@dataclass
class SyncReport:
    """Summary returned by :meth:`RAGPipeline.run_incremental_sync`."""

    discovered: int = 0
    bronze_upserts: int = 0
    silver_chunks: int = 0
    embedded_chunks: int = 0
    sink_upserts: int = 0
    sink_deletes: int = 0
    quarantined: int = 0
    """Files that failed to parse and were moved to the DLQ."""
    batches_processed: int = 0
    """Number of streaming batches the pipeline ran (1 when streaming is off)."""
    maintenance: MaintenanceReport | None = None
    """Auto-compaction summary, or None when maintenance was skipped."""
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        maint = (
            f", optimized={list(self.maintenance.optimized.keys())}"
            if self.maintenance and self.maintenance.optimized
            else ""
        )
        return (
            f"SyncReport(discovered={self.discovered}, "
            f"bronze_upserts={self.bronze_upserts}, "
            f"silver_chunks={self.silver_chunks}, "
            f"embedded={self.embedded_chunks}, "
            f"sink_upserts={self.sink_upserts}, sink_deletes={self.sink_deletes}, "
            f"quarantined={self.quarantined}, batches={self.batches_processed}, "
            f"duration={self.duration_seconds:.2f}s, errors={len(self.errors)}{maint})"
        )


class RAGPipeline:
    """The top-level orchestrator.

    Use the fluent builder for the common case::

        pipeline = (
            RAGPipeline(storage_uri="abfss://lake@acct.dfs.core.windows.net/")
            .with_processor(PolarsProcessor(chunk_size=512, chunk_overlap=50))
            .with_embedder(VoyageEmbedder(model="voyage-2"))
            .with_sink(MongoVectorSink(connection_string=..., db="rag", collection="legal"))
        )
        pipeline.run_incremental_sync(source="raw_crawled_data/")

    Or load everything from YAML::

        cfg = PipelineConfig.from_yaml("pipeline.yaml")
        pipeline = RAGPipeline.from_config(cfg)
        pipeline.run_incremental_sync()

    Args:
        storage_uri: Root URI for the Medallion tables. Ignored if
            ``storage`` is supplied explicitly.
        storage: A pre-built :class:`BaseStorage`. Takes precedence over
            ``storage_uri``.
        storage_options: Forwarded to :class:`DeltaLakeStorage`.
    """

    def __init__(
        self,
        storage_uri: str | None = None,
        *,
        storage: BaseStorage | None = None,
        storage_options: dict[str, str] | None = None,
        streaming_batch_size: int = 0,
        maintenance: MaintenanceConfig | None = None,
        write_quarantine: bool = True,
        vector_storage: VectorStorageConfig | None = None,
    ) -> None:
        """Args:
        storage_uri: Root URI for the Medallion tables.
        storage: A pre-built :class:`BaseStorage` (overrides ``storage_uri``).
        storage_options: Forwarded to :class:`DeltaLakeStorage`.
        streaming_batch_size: When > 0, the pipeline processes ingested
            files in batches of this many *source items* per round
            (Bronze -> Silver -> Gold). Bounds RAM regardless of how
            many files the ingestor discovers in a single call.
        maintenance: :class:`MaintenanceConfig` controlling auto
            compaction. Defaults to ``MaintenanceConfig()`` (enabled
            with conservative thresholds). Pass
            ``MaintenanceConfig(enabled=False)`` to disable.
        write_quarantine: When True (default), parser failures are
            additionally written to a ``quarantine`` Delta table for
            forensic inspection (see :meth:`list_quarantine`).
        """
        if storage is None:
            if not storage_uri:
                raise ValueError("RAGPipeline needs either `storage_uri=` or `storage=`.")
            storage = DeltaLakeStorage(
                storage_uri,
                storage_options=storage_options,
                vector_storage=vector_storage,
            )
        elif vector_storage is not None and hasattr(storage, "vector_storage"):
            # Allow callers to inject the storage AND tweak vector storage.
            storage.vector_storage = vector_storage
        self._storage = storage

        self._ingestor: BaseIngestor = FileSystemIngestor()
        self._parser: BaseParser = AutoParser()
        self._processor: BaseProcessor = PolarsProcessor()
        self._embedder: BaseEmbedder | None = None
        self._sinks: list[BaseSink] = []
        self.streaming_batch_size = max(0, int(streaming_batch_size))
        self._maintenance_cfg = maintenance or MaintenanceConfig()
        self.write_quarantine = bool(write_quarantine)

    # ------------------------------------------------------------------
    # Builder
    # ------------------------------------------------------------------
    def with_storage(self, storage: BaseStorage) -> RAGPipeline:
        self._storage = storage
        return self

    def with_ingestor(self, ingestor: BaseIngestor) -> RAGPipeline:
        self._ingestor = ingestor
        return self

    def with_parser(self, parser: BaseParser) -> RAGPipeline:
        self._parser = parser
        return self

    def with_processor(self, processor: BaseProcessor) -> RAGPipeline:
        self._processor = processor
        return self

    def with_embedder(self, embedder: BaseEmbedder) -> RAGPipeline:
        self._embedder = embedder
        return self

    def with_sink(self, sink: BaseSink) -> RAGPipeline:
        # Storage-aware sinks (e.g. NativeLakeSink) get the storage wired in
        # automatically so they can read Gold without the user repeating the URI.
        if hasattr(sink, "set_storage") and callable(sink.set_storage):
            sink.set_storage(self._storage)
        self._sinks.append(sink)
        return self

    # Convenience getter (used by docs / smoke tests)
    @property
    def storage(self) -> BaseStorage:
        return self._storage

    @property
    def sink(self) -> BaseSink:
        if not self._sinks:
            raise RuntimeError("No sink configured.")
        return self._sinks[0]

    @property
    def sinks(self) -> list[BaseSink]:
        return list(self._sinks)

    # ------------------------------------------------------------------
    # Config-driven builder
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: PipelineConfig) -> RAGPipeline:
        """Build a pipeline from a validated :class:`PipelineConfig`."""
        storage = DeltaLakeStorage(
            cfg.storage.uri,
            storage_options=cfg.storage.options or None,
        )
        pipe = cls(storage=storage)

        pipe.with_processor(
            PolarsProcessor(
                chunk_size=cfg.processor.chunk_size,
                chunk_overlap=cfg.processor.chunk_overlap,
                strategy=cfg.processor.strategy,
                **cfg.processor.options,
            )
        )

        pipe.with_parser(_resolve_parser(cfg.parser.type, cfg.parser.options))

        if cfg.embedder.type:
            pipe.with_embedder(
                _resolve_embedder(
                    cfg.embedder.type,
                    model=cfg.embedder.model,
                    batch_size=cfg.embedder.batch_size,
                    max_retries=cfg.embedder.max_retries,
                    options=cfg.embedder.options,
                )
            )

        pipe.with_sink(_resolve_sink(cfg.sink.type, cfg.sink.options))
        return pipe

    # ------------------------------------------------------------------
    # The big one
    # ------------------------------------------------------------------
    def run_incremental_sync(self, source: str | None = None) -> SyncReport:
        """Run a full incremental sync end-to-end.

        When ``streaming_batch_size`` (set on the pipeline) is > 0,
        ingested files are processed in batches of that size rather
        than all at once -- bounding RAM regardless of corpus size.

        Args:
            source: Override of the ingestor source. Optional if the
                ingestor was preconfigured with one.

        Returns:
            :class:`SyncReport` with counts at every layer (and any
            quarantined files / maintenance actions).
        """
        if self._embedder is None:
            raise RuntimeError("Pipeline has no embedder. Call .with_embedder(...).")
        if not self._sinks:
            raise RuntimeError("Pipeline has no sinks. Call .with_sink(...).")

        report = SyncReport()
        started = datetime.now(tz=timezone.utc)

        if source is None:
            raise ValueError("Pass `source=` to run_incremental_sync (or preconfigure it).")

        items = list(self._ingestor.discover(source))
        report.discovered = len(items)
        if not items:
            logger.info("Ingestor discovered 0 items under %s", source)
            self._stage_sync_sinks(report)
            self._stage_maintenance(report)
            report.duration_seconds = (datetime.now(tz=timezone.utc) - started).total_seconds()
            return report

        logger.info("Ingestor discovered %d items under %s", len(items), source)

        # --------------------------------------------------------------
        # Process items in batches to bound RAM (default = single batch)
        # --------------------------------------------------------------
        batch_size = self.streaming_batch_size or len(items)
        for batch_idx, item_batch in enumerate(_chunked_list(items, batch_size)):
            report.batches_processed += 1
            logger.info(
                "Pipeline batch %d (items %d..%d of %d)",
                batch_idx + 1,
                batch_idx * batch_size + 1,
                min((batch_idx + 1) * batch_size, len(items)),
                len(items),
            )

            bronze_new = self._stage_ingest_batch(item_batch, report)
            if not bronze_new.is_empty():
                self._storage.merge(StorageLayer.BRONZE, bronze_new, key="doc_id")

            silver_changed = self._stage_process(bronze_new, report)
            if not silver_changed.is_empty():
                self._storage.merge(StorageLayer.SILVER, silver_changed, key="chunk_id")

            new_gold = self._stage_embed(silver_changed, report)
            if not new_gold.is_empty():
                self._storage.merge(StorageLayer.GOLD, new_gold, key="chunk_id")

            self._stage_cascade_deletes(bronze_new, report)

        # --------------------------------------------------------------
        # Sink sync runs once at the end across all newly-written Gold
        # rows (CDF picks them up in order).
        # --------------------------------------------------------------
        self._stage_sync_sinks(report)

        # Auto-compact if file counts exceed the threshold.
        self._stage_maintenance(report)

        report.duration_seconds = (datetime.now(tz=timezone.utc) - started).total_seconds()
        logger.info("Sync complete: %s", report)
        return report

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------
    def _stage_ingest_batch(
        self,
        items: list[SourceItem],
        report: SyncReport,
    ) -> pl.DataFrame:
        """Parse a batch of source items into Bronze rows.

        Files that throw on ``parser.parse(uri)`` are captured into a
        Dead-Letter-Queue Delta table (when ``write_quarantine`` is
        on) instead of taking down the whole batch.
        """
        if not items:
            return pl.DataFrame(schema=BRONZE_SCHEMA)

        parsed_frames: list[pl.DataFrame] = []
        quarantine_rows: list[dict] = []
        for item in items:
            try:
                df = self._parser.parse(item.uri)
            except Exception as e:
                msg = f"parser failed on {item.uri}: {e!r}"
                logger.warning("Quarantining %s: %r", item.uri, e)
                report.errors.append(msg)
                quarantine_rows.append(self._make_quarantine_row(item, e))
                continue

            if df.is_empty():
                continue

            df = df.with_columns(
                [
                    pl.lit(item.uri).alias("source_uri"),
                    pl.col("raw_text")
                    .map_elements(stable_text_hash, return_dtype=pl.Utf8)
                    .alias("content_hash"),
                    pl.lit(datetime.now(tz=timezone.utc)).alias("ingested_at"),
                    pl.lit(self._parser.name).alias("parser_name"),
                ]
            )
            parsed_frames.append(df)

        # Persist quarantine rows.
        if quarantine_rows:
            report.quarantined += len(quarantine_rows)
            if self.write_quarantine:
                self._append_quarantine(quarantine_rows)

        if not parsed_frames:
            return pl.DataFrame(schema=BRONZE_SCHEMA)

        bronze = pl.concat(parsed_frames, how="diagonal_relaxed")

        existing = self._storage.read(StorageLayer.BRONZE, columns=["doc_id", "content_hash"])
        if not existing.is_empty():
            existing_pairs = {
                (row["doc_id"], row["content_hash"]) for row in existing.iter_rows(named=True)
            }
            bronze = bronze.filter(
                ~pl.struct(["doc_id", "content_hash"]).map_elements(
                    lambda s: (s["doc_id"], s["content_hash"]) in existing_pairs,
                    return_dtype=pl.Boolean,
                )
            )

        keep = list(BRONZE_SCHEMA.keys())
        bronze = bronze.select([c for c in keep if c in bronze.columns])
        report.bronze_upserts += bronze.height
        logger.info("Bronze upserts: %d new/changed rows", bronze.height)
        return bronze

    @staticmethod
    def _make_quarantine_row(item: SourceItem, exc: Exception) -> dict:
        import json as _json
        import traceback

        return {
            "source_uri": item.uri,
            "doc_id": item.suggested_doc_id,
            "parser_name": "<unknown>",
            "error_type": type(exc).__name__,
            "error_message": str(exc) or repr(exc),
            "stack_trace": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            "quarantined_at": datetime.now(tz=timezone.utc),
            "metadata": _json.dumps(item.metadata or {}, default=str),
            "retry_count": 0,
        }

    def _append_quarantine(self, rows: list[dict]) -> None:
        try:
            df = pl.DataFrame(rows, schema=QUARANTINE_SCHEMA)
            self._storage.append(StorageLayer.QUARANTINE, df)
        except Exception as e:  # pragma: no cover - quarantine must not crash
            logger.warning("Could not append to quarantine table: %r", e)

    def _stage_process(self, bronze_new: pl.DataFrame, report: SyncReport) -> pl.DataFrame:
        if bronze_new.is_empty():
            return pl.DataFrame(schema=self._processor.OUTPUT_SCHEMA)
        silver = self._processor.process(bronze_new)
        report.silver_chunks += silver.height  # accumulate across batches
        logger.info("Silver chunks produced: %d", silver.height)
        return silver

    def _stage_embed(self, silver: pl.DataFrame, report: SyncReport) -> pl.DataFrame:
        # `run_incremental_sync` has already verified `self._embedder is not None`.
        embedder = self._embedder
        assert embedder is not None  # for type-checkers

        if silver.is_empty():
            return pl.DataFrame(schema=embedder.OUTPUT_SCHEMA)

        existing_gold = self._storage.read(StorageLayer.GOLD, columns=["chunk_id", "content_hash"])
        if not existing_gold.is_empty():
            existing_pairs = {
                (r["chunk_id"], r["content_hash"]) for r in existing_gold.iter_rows(named=True)
            }
            to_embed = silver.filter(
                ~pl.struct(["chunk_id", "content_hash"]).map_elements(
                    lambda s: (s["chunk_id"], s["content_hash"]) in existing_pairs,
                    return_dtype=pl.Boolean,
                )
            )
        else:
            to_embed = silver

        if to_embed.is_empty():
            logger.info("All Silver chunks already present in Gold; nothing to embed.")
            return pl.DataFrame(schema=embedder.OUTPUT_SCHEMA)

        gold = embedder.embed(to_embed)
        report.embedded_chunks += gold.height  # accumulate across batches
        logger.info("Embedded %d new chunks via %s", gold.height, embedder.name)
        return gold

    def _stage_cascade_deletes(self, bronze_new: pl.DataFrame, report: SyncReport) -> None:
        if bronze_new.is_empty():
            return
        # Doc-level updates: stale chunks (older content_hash) should be
        # deleted from Silver/Gold. We rely on `source_doc_hash` carried
        # through the processor.
        for row in bronze_new.iter_rows(named=True):
            doc_id, new_hash = row["doc_id"], row["content_hash"]
            predicate = f"doc_id = '{_sql_escape(doc_id)}' AND source_doc_hash <> '{new_hash}'"
            try:
                self._storage.delete(StorageLayer.SILVER, predicate=predicate)
            except Exception as e:  # pragma: no cover
                logger.warning("Cascade delete on Silver failed for %s: %r", doc_id, e)

    def _stage_sync_sinks(self, report: SyncReport) -> None:
        for sink in self._sinks:
            try:
                self._sync_one_sink(sink, report)
            except Exception as e:  # pragma: no cover
                logger.exception("Sink %s sync failed: %r", sink.name, e)
                report.errors.append(f"sink:{sink.name}: {e!r}")

    def _sync_one_sink(self, sink: BaseSink, report: SyncReport) -> None:
        last_version = self._read_sink_watermark(sink)

        events = self._storage.iter_changes(
            StorageLayer.GOLD, starting_version=last_version, key="chunk_id"
        )
        if not events:
            logger.info("Sink %s up to date (version >= %d).", sink.name, last_version)
            return

        upserts_rows: list[dict] = []
        delete_ids: list[str] = []
        latest_version = last_version
        for ev in events:
            latest_version = max(latest_version, ev.version)
            if ev.op in ("insert", "update") and ev.row is not None:
                upserts_rows.append(ev.row)
            elif ev.op == "delete":
                delete_ids.append(ev.chunk_id)

        if upserts_rows:
            df = pl.DataFrame(upserts_rows)
            dim = self._infer_vector_dim(df)
            if dim:
                sink.ensure_schema(dim=dim)
            res = sink.upsert(df)
            report.sink_upserts += res.n_upserted

        if delete_ids:
            res = sink.delete(delete_ids)
            report.sink_deletes += res.n_deleted

        # Persist the watermark in BOTH places (sink-side preferred, but
        # the storage-side checkpoint is a free safety net for sinks that
        # don't implement watermarking yet).
        self._write_sink_watermark(sink, latest_version)

    # ------------------------------------------------------------------
    # Watermark helpers (split-brain protection)
    # ------------------------------------------------------------------
    def _read_sink_watermark(self, sink: BaseSink) -> int:
        try:
            wm = sink.read_watermark()
        except Exception as e:
            logger.debug("sink %s read_watermark failed: %r", sink.name, e)
            wm = None
        if wm is not None:
            return int(wm)
        if isinstance(self._storage, DeltaLakeStorage):
            return self._storage.read_checkpoint(sink.name)
        return -1

    def _write_sink_watermark(self, sink: BaseSink, version: int) -> None:
        try:
            sink.write_watermark(version)
        except Exception as e:
            logger.debug("sink %s write_watermark failed: %r", sink.name, e)
        if isinstance(self._storage, DeltaLakeStorage):
            self._storage.write_checkpoint(sink.name, version)

    # ------------------------------------------------------------------
    # Auto-maintenance (small file problem)
    # ------------------------------------------------------------------
    def _stage_maintenance(self, report: SyncReport) -> None:
        if not self._maintenance_cfg.enabled:
            return
        try:
            runner = MaintenanceRunner(self._storage, self._maintenance_cfg)
            report.maintenance = runner.run()
            if report.maintenance.optimized:
                logger.info(
                    "Auto-compaction: %s",
                    {
                        layer.value: f"{before}->{after}"
                        for layer, (before, after) in report.maintenance.optimized.items()
                    },
                )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Maintenance run failed: %r", e)
            report.errors.append(f"maintenance: {e!r}")

    # ------------------------------------------------------------------
    # High-level search (delegates to a sink)
    # ------------------------------------------------------------------
    def search(
        self,
        query: str | list[float],
        *,
        top_k: int = 5,
        filter: dict[str, object] | None = None,
        sink: BaseSink | str | None = None,
    ) -> pl.DataFrame:
        """Embed (if needed) and search via a configured sink.

        Args:
            query: Either a free-text string (which will be embedded
                with the configured embedder) or a pre-computed
                embedding vector.
            top_k: Maximum number of hits to return.
            filter: Optional metadata filter dict, forwarded to the
                sink's :meth:`search`.
            sink: Optional sink selector -- either a sink instance, or
                its short ``name``. Defaults to the first registered
                sink.

        Returns:
            A Polars DataFrame with at least ``chunk_id``, ``text``,
            and ``score`` columns (plus whatever the sink provides).
        """
        if not self._sinks:
            raise RuntimeError("Pipeline has no sinks configured.")

        chosen: BaseSink
        if sink is None:
            chosen = self._sinks[0]
        elif isinstance(sink, str):
            for s in self._sinks:
                if getattr(s, "name", None) == sink:
                    chosen = s
                    break
            else:
                raise ValueError(f"No sink named {sink!r} registered.")
        else:
            chosen = sink

        if isinstance(query, str):
            if self._embedder is None:
                raise RuntimeError(
                    "Pipeline has no embedder; cannot embed a text query. "
                    "Pass a pre-computed vector instead."
                )
            [query_vec] = self._embedder.embed_batch([query])
        else:
            query_vec = list(query)

        return chosen.search(query_vec, k=top_k, filter=filter)

    # ------------------------------------------------------------------
    # Quarantine helpers (Dead Letter Queue inspection / requeue)
    # ------------------------------------------------------------------
    def list_quarantine(self) -> pl.DataFrame:
        """Return every row currently in the DLQ."""
        return self._storage.read(StorageLayer.QUARANTINE)

    def requeue_quarantine(self, source_uris: list[str] | None = None) -> SyncReport:
        """Re-attempt a list of source URIs from the DLQ.

        Args:
            source_uris: Specific URIs to re-attempt. If ``None``,
                every row in the DLQ is retried.

        Returns:
            A :class:`SyncReport` for the requeue run. Successfully
            re-parsed URIs are removed from the DLQ; the rest stay
            (with ``retry_count`` incremented).
        """
        dlq = self.list_quarantine()
        if dlq.is_empty():
            return SyncReport()

        if source_uris is not None:
            allow = set(source_uris)
            dlq = dlq.filter(pl.col("source_uri").is_in(list(allow)))

        report = SyncReport()
        report.discovered = dlq.height
        items = [
            SourceItem(
                uri=row["source_uri"],
                suggested_doc_id=row["doc_id"] or row["source_uri"],
                metadata={"requeued": True, "previous_retries": int(row["retry_count"])},
            )
            for row in dlq.iter_rows(named=True)
        ]
        bronze_new = self._stage_ingest_batch(items, report)
        if not bronze_new.is_empty():
            self._storage.merge(StorageLayer.BRONZE, bronze_new, key="doc_id")
            silver_changed = self._stage_process(bronze_new, report)
            if not silver_changed.is_empty():
                self._storage.merge(StorageLayer.SILVER, silver_changed, key="chunk_id")
            new_gold = self._stage_embed(silver_changed, report)
            if not new_gold.is_empty():
                self._storage.merge(StorageLayer.GOLD, new_gold, key="chunk_id")

        # Drop successfully-reparsed URIs from the DLQ.
        if bronze_new.height:
            success_uris = set(bronze_new["source_uri"].to_list())
            for uri in success_uris:
                self._storage.delete(
                    StorageLayer.QUARANTINE,
                    predicate=f"source_uri = '{_sql_escape(uri)}'",
                )
        return report

    @staticmethod
    def _infer_vector_dim(df: pl.DataFrame) -> int:
        if "vector_dim" in df.columns and df.height:
            try:
                return int(df["vector_dim"][0])
            except Exception:
                pass
        for col in ("vector", "embedding"):
            if col in df.columns and df.height:
                first = df[col][0]
                if first is not None:
                    return len(first)
        return 0


# ---------------------------------------------------------------------------
# Resolver helpers (string / dotted-path -> concrete class)
# ---------------------------------------------------------------------------
def _resolve_parser(kind: str, options: dict) -> BaseParser:
    if kind == "auto":
        return AutoParser(**options)
    if kind == "simple_text":
        from lake4rag.parsers.text import SimpleTextParser

        return SimpleTextParser(**options)
    if kind == "fast_pdf":
        from lake4rag.parsers.pdf import FastPDFParser

        return FastPDFParser(**options)
    return _import_dotted(kind)(**options)


def _resolve_embedder(
    kind: str,
    *,
    model: str | None,
    batch_size: int,
    max_retries: int,
    options: dict,
) -> BaseEmbedder:
    from lake4rag.embedder import get_embedder

    common: dict[str, object] = {}
    # Only forward model / batch_size / max_retries when the target embedder
    # accepts them (MockEmbedder doesn't accept `model` or `max_retries`).
    if model is not None and kind not in ("mock", "hash"):
        common["model"] = model
    if kind not in ("mock", "hash"):
        common["batch_size"] = batch_size
        common["max_retries"] = max_retries
    common.update(options or {})
    return get_embedder(kind, **common)


def _resolve_sink(kind: str, options: dict) -> BaseSink:
    from lake4rag.sinks import get_sink

    return get_sink(kind, **(options or {}))


def _import_dotted(path: str):  # type: ignore[no-untyped-def]
    if "." not in path:
        raise ValueError(f"Cannot resolve {path!r}; expected a dotted module path.")
    module, _, attr = path.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def _sql_escape(value: str) -> str:
    return value.replace("'", "''")


def _chunked_list(seq: list, n: int):
    """Yield ``seq`` in chunks of size ``n``."""
    if n <= 0:
        yield seq
        return
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _ensure_path(p: str | Path) -> Path:
    return p if isinstance(p, Path) else Path(p)
