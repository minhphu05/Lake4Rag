# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Embedder cost tracking.

Per-embedder running totals for tokens, requests, and dollars. Lake4Rag
exposes ``embedder.cost`` so users can budget runs without surprises.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostTracker:
    """Aggregates token usage and dollar cost across requests."""

    total_tokens: int = 0
    total_requests: int = 0
    total_cost_usd: float = 0.0
    per_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def record(self, *, model: str, tokens: int, price_per_1m_tokens_usd: float) -> None:
        """Record a single embedding API call.

        Args:
            model: Model identifier (e.g. ``"voyage-2"``).
            tokens: Total tokens billed for this call.
            price_per_1m_tokens_usd: Provider-published price.
        """
        self.total_tokens += tokens
        self.total_requests += 1
        usd = tokens * price_per_1m_tokens_usd / 1_000_000
        self.total_cost_usd += usd

        bucket = self.per_model.setdefault(model, {"tokens": 0, "requests": 0, "cost_usd": 0.0})
        bucket["tokens"] = float(bucket["tokens"]) + tokens
        bucket["requests"] = float(bucket["requests"]) + 1
        bucket["cost_usd"] = float(bucket["cost_usd"]) + usd

    def reset(self) -> None:
        self.total_tokens = 0
        self.total_requests = 0
        self.total_cost_usd = 0.0
        self.per_model.clear()

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CostTracker(tokens={self.total_tokens:,}, "
            f"requests={self.total_requests}, "
            f"usd=${self.total_cost_usd:.4f})"
        )


__all__ = ["CostTracker"]
