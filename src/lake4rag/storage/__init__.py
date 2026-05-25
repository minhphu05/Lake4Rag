# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Storage layer: pluggable, defaults to Delta Lake via ``delta-rs``."""

from __future__ import annotations

from lake4rag.storage.base import BaseStorage, ChangeEvent, StorageLayer
from lake4rag.storage.delta import DeltaLakeStorage
from lake4rag.storage.maintenance import (
    MaintenanceConfig,
    MaintenanceReport,
    MaintenanceRunner,
)
from lake4rag.storage.vector_optimization import (
    VectorStorageConfig,
    cast_vector_for_storage,
    cast_vector_from_storage,
)

__all__ = [
    "BaseStorage",
    "ChangeEvent",
    "DeltaLakeStorage",
    "MaintenanceConfig",
    "MaintenanceReport",
    "MaintenanceRunner",
    "StorageLayer",
    "VectorStorageConfig",
    "cast_vector_for_storage",
    "cast_vector_from_storage",
]
