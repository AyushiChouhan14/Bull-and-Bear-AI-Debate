"""Local sentence-transformer embeddings."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Protocol, cast

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
Encoder = Callable[[Sequence[str]], np.ndarray]


class _SentenceModel(Protocol):
    """The encode method this module uses from sentence-transformers."""

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = ...,
        normalize_embeddings: bool = ...,
        show_progress_bar: bool = ...,
    ) -> object:
        """Return one vector per text."""


class Embedder:
    """Encode text with BAAI/bge-small-en-v1.5 in batches and L2-normalize."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        batch_size: int = 32,
        encoder: Encoder | None = None,
    ) -> None:
        """Use encoder in tests. Otherwise the named sentence-transformer is loaded on first use."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.model_name = model_name
        self.batch_size = batch_size
        self._encoder = encoder
        self._model: _SentenceModel | None = None

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        """Return one normalized vector per text.

        Queries get the BGE retrieval prefix. Passages are encoded as written.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prepared = [f"{QUERY_PREFIX}{text}" if is_query else text for text in texts]
        batches = [
            self._encode_batch(prepared[start : start + self.batch_size])
            for start in range(0, len(prepared), self.batch_size)
        ]
        return l2_normalize(np.vstack(batches))

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is not None:
            return np.asarray(self._encoder(texts), dtype=np.float32)
        model = self._load_model()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _load_model(self) -> _SentenceModel:
        model = self._model
        if model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            model = cast(_SentenceModel, SentenceTransformer(self.model_name))
            self._model = model
        return model


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length. A zero row stays zero."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-12)
    normalized = matrix / safe
    normalized[norms.ravel() == 0.0] = 0.0
    return normalized.astype(np.float32)
