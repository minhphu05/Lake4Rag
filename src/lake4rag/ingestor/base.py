# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Abstract ingestor.

An ingestor's only responsibility is to **discover** source items
(files, URLs, blobs) and yield them as :class:`SourceItem`s. Actual
parsing (turning bytes into text) is delegated to a
:class:`BaseParser`.

This split keeps the ingestor I/O-bound and trivial to swap with, e.g.,
a Kafka or Event Hubs streaming ingestor in the future.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SourceItem:
    """A pointer to one document discovered by an ingestor.

    Ingestors do **not** read the file contents -- they just point at
    them. The parser opens the URI when its ``parse()`` is called.
    """

    uri: str
    suggested_doc_id: str
    metadata: dict = field(default_factory=dict)


class BaseIngestor(ABC):
    """Discovers source items to feed into the pipeline."""

    name: str = "base"

    @abstractmethod
    def discover(self, source: str) -> Iterable[SourceItem]:
        """Yield every :class:`SourceItem` found under ``source``."""
