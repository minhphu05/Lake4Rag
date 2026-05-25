# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Lake4Rag uses the standard ``logging`` module so it plays nicely with
host applications. We only configure a sensible default handler if the
user has not configured one already.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Final

_DEFAULT_FORMAT: Final[str] = "%(asctime)s | %(levelname)-7s | %(name)-30s | %(message)s"
_DEFAULT_DATEFMT: Final[str] = "%Y-%m-%d %H:%M:%S"
_LAKE4RAG_LOGGER: Final[str] = "lake4rag"

_configured = False


def _configure_root_once() -> None:
    """Attach a single Stream handler if nothing is configured yet.

    We *never* call ``logging.basicConfig`` because it has global side
    effects on the host application. We only attach a handler to the
    ``lake4rag`` logger.
    """
    global _configured
    if _configured:
        return

    logger = logging.getLogger(_LAKE4RAG_LOGGER)
    if logger.handlers:
        _configured = True
        return

    level_name = os.environ.get("LAKE4RAG_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, _DEFAULT_DATEFMT))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the ``lake4rag`` namespace.

    Args:
        name: Module name. Typically ``__name__``.

    Returns:
        A configured :class:`logging.Logger`.
    """
    _configure_root_once()
    if name.startswith(_LAKE4RAG_LOGGER):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LAKE4RAG_LOGGER}.{name}")
