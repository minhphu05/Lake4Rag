# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Shared retry primitives used by every embedder backend.

Sync and async retry controllers built on ``tenacity`` with
exponential backoff + jitter. Each backend declares the provider's
transient exceptions (``RETRYABLE_EXCEPTIONS``); the shared controller
handles the rest.
"""

from __future__ import annotations

from collections.abc import Callable

from tenacity import (
    AsyncRetrying,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)


def make_retry_controller(
    *,
    max_attempts: int = 5,
    initial_wait: float = 1.0,
    max_wait: float = 32.0,
    retry_on: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
) -> Retrying:
    """Return a ``tenacity.Retrying`` configured with Lake4Rag defaults."""
    return Retrying(
        reraise=True,
        stop=stop_after_attempt(max(1, max_attempts)),
        wait=wait_exponential_jitter(initial=initial_wait, max=max_wait),
        retry=retry_if_exception_type(retry_on),
    )


def make_async_retry_controller(
    *,
    max_attempts: int = 5,
    initial_wait: float = 1.0,
    max_wait: float = 32.0,
    retry_on: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
) -> AsyncRetrying:
    """Async counterpart of :func:`make_retry_controller`."""
    return AsyncRetrying(
        reraise=True,
        stop=stop_after_attempt(max(1, max_attempts)),
        wait=wait_exponential_jitter(initial=initial_wait, max=max_wait),
        retry=retry_if_exception_type(retry_on),
    )


def call_with_retry(
    fn: Callable[..., object],
    *args,
    max_attempts: int = 5,
    initial_wait: float = 1.0,
    max_wait: float = 32.0,
    retry_on: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
    **kwargs,
):
    """Run ``fn(*args, **kwargs)`` with the standard retry policy."""
    controller = make_retry_controller(
        max_attempts=max_attempts,
        initial_wait=initial_wait,
        max_wait=max_wait,
        retry_on=retry_on,
    )
    for attempt in controller:
        with attempt:
            return fn(*args, **kwargs)
    return None  # unreachable -- tenacity reraises on exhaustion


__all__ = [
    "call_with_retry",
    "make_async_retry_controller",
    "make_retry_controller",
]
