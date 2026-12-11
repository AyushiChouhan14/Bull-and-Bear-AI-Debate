"""Split filing sections into retrieval chunks."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

CHUNK_WORDS = 400
OVERLAP_WORDS = 60


class Chunk(BaseModel):
    """One overlapping passage from a filing section."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    ticker: str
    form: str
    filing_date: str
    section: str
    text: str


@dataclass(frozen=True)
class FilingSection:
    """Text from one item of one filing."""

    ticker: str
    form: str
    filing_date: str
    section: str
    text: str


def chunk_sections(sections: list[FilingSection] | tuple[FilingSection, ...]) -> list[Chunk]:
    """Split each section into about 400-word chunks with a 60-word overlap.

    Chunk ids run E1, E2, ... across every section in order.
    """
    chunks: list[Chunk] = []
    next_id = 1
    for section in sections:
        produced = chunk_section(section, start_id=next_id)
        chunks.extend(produced)
        next_id += len(produced)
    return chunks


def chunk_section(section: FilingSection, *, start_id: int = 1) -> list[Chunk]:
    """Split one section. start_id is the numeric part of the first chunk id."""
    if start_id < 1:
        raise ValueError("start_id must be 1 or greater.")
    words = section.text.split()
    spans = _windows(words, CHUNK_WORDS, OVERLAP_WORDS)
    ticker = section.ticker.strip().upper()
    chunks: list[Chunk] = []
    for offset, (start, end) in enumerate(spans):
        chunks.append(
            Chunk(
                chunk_id=f"E{start_id + offset}",
                ticker=ticker,
                form=section.form.strip(),
                filing_date=section.filing_date.strip(),
                section=section.section.strip(),
                text=" ".join(words[start:end]),
            )
        )
    return chunks


def _windows(words: list[str], size: int, overlap: int) -> list[tuple[int, int]]:
    """Return half-open word spans. The next span starts size - overlap words later."""
    if size < 1:
        raise ValueError("Chunk size must be at least 1 word.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be zero or more and smaller than the chunk size.")
    if not words:
        return []
    if len(words) <= size:
        return [(0, len(words))]
    step = size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        spans.append((start, end))
        if end >= len(words):
            break
        start += step
    return spans
