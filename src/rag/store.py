"""FAISS vector store for filing chunks."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel, ConfigDict

from src.config import CACHE_DIR
from src.rag.chunker import Chunk
from src.rag.embedder import Embedder

logger = logging.getLogger(__name__)

INDEX_NAME = "index.faiss"
CHUNKS_NAME = "chunks.json"


class StoreError(RuntimeError):
    """Raised when a FAISS index cannot be built, loaded, or searched."""


class SearchHit(BaseModel):
    """One retrieved chunk and its cosine similarity."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float


class FaissStore:
    """Cosine index of filing chunks, saved under data/cache/{ticker}."""

    def __init__(
        self,
        ticker: str,
        *,
        cache_dir: Path | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        """Point at this ticker's cache folder. The embedding model loads on build or search."""
        self.ticker = _clean_ticker(ticker)
        root = CACHE_DIR if cache_dir is None else cache_dir
        self.directory = root / self.ticker
        self.embedder = embedder if embedder is not None else Embedder()
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] | None = None

    def build(self, chunks: Sequence[Chunk], vectors: np.ndarray | None = None) -> None:
        """Embed chunks and replace the on-disk index for this ticker.

        Pass vectors to reuse an embedding that was already computed.
        """
        if not chunks:
            raise StoreError("Cannot build an index with no chunks.")
        if vectors is None:
            vectors = self.embedder.encode([chunk.text for chunk in chunks], is_query=False)
        else:
            vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[0] != len(chunks):
            raise StoreError("Embedder returned a different number of vectors than chunks.")
        index = faiss.IndexFlatIP(int(vectors.shape[1]))
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.directory / INDEX_NAME))
        payload = [chunk.model_dump() for chunk in chunks]
        (self.directory / CHUNKS_NAME).write_text(json.dumps(payload), encoding="utf-8")
        self._index = index
        self._chunks = list(chunks)
        logger.info("Built FAISS index for %s with %s chunks", self.ticker, len(chunks))

    def search(self, query: str, k: int, section_filter: str | None = None) -> list[SearchHit]:
        """Return the top k chunks for a query, optionally limited to one section."""
        if k < 1:
            raise ValueError("k must be at least 1.")
        self._ensure_loaded()
        assert self._index is not None
        assert self._chunks is not None
        if self._index.ntotal == 0:
            return []
        wanted = section_filter.strip().lower() if section_filter else ""
        fetch = self._index.ntotal if wanted else min(k, self._index.ntotal)
        query_vector = self.embedder.encode([query], is_query=True)
        scores, ids = self._index.search(np.ascontiguousarray(query_vector, dtype=np.float32), fetch)
        hits: list[SearchHit] = []
        for score, raw_id in zip(scores[0], ids[0]):
            position = int(raw_id)
            if position < 0 or position >= len(self._chunks):
                continue
            chunk = self._chunks[position]
            if wanted and chunk.section.lower() != wanted:
                continue
            hits.append(SearchHit(chunk=chunk, score=float(score)))
            if len(hits) == k:
                break
        return hits

    def _ensure_loaded(self) -> None:
        if self._index is not None and self._chunks is not None:
            return
        index_path = self.directory / INDEX_NAME
        chunk_path = self.directory / CHUNKS_NAME
        if not index_path.is_file() or not chunk_path.is_file():
            raise StoreError(
                f"No FAISS index for {self.ticker} at {self.directory}. Build the index before searching."
            )
        index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(chunk_path.read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw_chunks]
        if index.ntotal != len(chunks):
            raise StoreError(
                f"Index for {self.ticker} has {index.ntotal} vectors but {len(chunks)} chunk records."
            )
        self._index = index
        self._chunks = chunks


def _clean_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker is empty.")
    return symbol
