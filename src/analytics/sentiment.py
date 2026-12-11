"""Loughran-McDonald finance sentiment for MD&A tone."""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import pandas as pd

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

CATEGORIES = ("positive", "negative", "uncertainty", "litigious")
LEXICON_PATH = PROJECT_ROOT / "data" / "loughran_mcdonald_sample.csv"
FULL_DICTIONARY_URL = "https://sraf.nd.edu/loughranmcdonald-master-dictionary/"
_TOKEN = re.compile(r"[a-z]+")
_lexicon_cache: dict[str, set[str]] | None = None


class SentimentError(RuntimeError):
    """Raised when the Loughran-McDonald word list cannot be read."""


def score_text(text: str, *, lexicon: dict[str, set[str]] | None = None) -> dict[str, float]:
    """Count positive, negative, uncertainty, and litigious words per 1,000 words.

    The bundled list is a small sample. The full Loughran-McDonald master
    dictionary is published at https://sraf.nd.edu/loughranmcdonald-master-dictionary/
    """
    words = _tokens(text)
    selected = default_lexicon() if lexicon is None else lexicon
    counted = {category: sum(1 for word in words if word in selected.get(category, set())) for category in CATEGORIES}
    scale = 1000 / len(words) if words else 0.0
    scores: dict[str, float] = {"words": float(len(words))}
    for category in CATEGORIES:
        scores[f"{category}_per_1000"] = counted[category] * scale
    return scores


def compare_mda_tone(
    current: str,
    prior: str,
    *,
    lexicon: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """Compare this year's MD&A tone with last year's.

    Each row is one Loughran-McDonald category. change_per_1000 is this year
    minus last year, in word counts per 1,000 words.
    """
    selected = default_lexicon() if lexicon is None else lexicon
    current_scores = score_text(current, lexicon=selected)
    prior_scores = score_text(prior, lexicon=selected)
    rows = []
    for category in CATEGORIES:
        current_rate = current_scores[f"{category}_per_1000"]
        prior_rate = prior_scores[f"{category}_per_1000"]
        rows.append(
            {
                "category": category,
                "current_per_1000": current_rate,
                "prior_per_1000": prior_rate,
                "change_per_1000": current_rate - prior_rate,
            }
        )
    logger.debug(
        "MD&A tone current words=%s prior words=%s",
        current_scores["words"],
        prior_scores["words"],
    )
    return pd.DataFrame(rows)


def default_lexicon() -> dict[str, set[str]]:
    """Load the bundled sample word list once."""
    global _lexicon_cache
    if _lexicon_cache is None:
        _lexicon_cache = load_lexicon(LEXICON_PATH)
    return _lexicon_cache


def load_lexicon(path: Path) -> dict[str, set[str]]:
    """Read a word list CSV with one flag column per tone category."""
    if not path.is_file():
        raise SentimentError(
            f"Loughran-McDonald word list was not found at {path}. "
            f"Download the full master dictionary from {FULL_DICTIONARY_URL}"
        )
    grouped: dict[str, set[str]] = {category: set() for category in CATEGORIES}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(_without_comments(handle))
        if reader.fieldnames is None or "word" not in reader.fieldnames:
            raise SentimentError(f"{path} must have a word column and category flag columns.")
        for record in reader:
            word = str(record.get("word") or "").strip().lower()
            if not word:
                continue
            for category in CATEGORIES:
                if _flag(record.get(category)):
                    grouped[category].add(word)
    logger.debug("Loaded %s sentiment words from %s", sum(len(words) for words in grouped.values()), path)
    return grouped


def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if len(token) >= 2]


def _without_comments(handle: TextIO) -> Iterator[str]:
    """Skip note lines so the dictionary URL can live in the word list."""
    for line in handle:
        if line.lstrip().startswith("#"):
            continue
        yield line


def _flag(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}
