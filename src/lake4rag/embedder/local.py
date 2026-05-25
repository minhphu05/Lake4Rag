# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Local sentence-transformers embedder.

Runs entirely on your hardware -- no API key, no network. Best for
air-gapped deployments and for the "cheap chunking embedder" pattern
documented in :doc:`docs/architecture/stateful-rag`.
"""

from __future__ import annotations

from lake4rag.embedder.base import BaseEmbedder
from lake4rag.embedder.registry import register_embedder


@register_embedder("local")
@register_embedder("sentence_transformers")
class LocalSentenceTransformersEmbedder(BaseEmbedder):
    """Embed text via a local ``sentence-transformers`` model.

    Args:
        model: Hugging Face repo id (e.g. ``"sentence-transformers/all-MiniLM-L6-v2"``,
            ``"BAAI/bge-m3"``).
        device: ``"cpu"`` (default), ``"cuda"``, ``"mps"``, etc.
        batch_size: Texts per ``encode`` call.
        normalize_embeddings: L2-normalise outputs (recommended for
            cosine similarity).
        trust_remote_code: Forwarded to HF ``trust_remote_code``.
    """

    name = "local"
    PRICE_PER_1M_TOKENS_USD = 0.0  # local => free

    def __init__(
        self,
        *,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "LocalSentenceTransformersEmbedder requires the 'local' extra. "
                "Install with: pip install 'lake4rag[local]' "
                "(which pulls sentence-transformers + torch)."
            ) from e

        from sentence_transformers import SentenceTransformer

        self.model = model
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.max_retries = 1  # local => no transient failures
        self._st = SentenceTransformer(model, device=device, trust_remote_code=trust_remote_code)
        self.dim = int(self._st.get_sentence_embedding_dimension() or 0)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors = self._st.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(map(float, v)) for v in vectors]


__all__ = ["LocalSentenceTransformersEmbedder"]
