"""Item 1A year-over-year risk-factor comparison."""

from __future__ import annotations

import logging
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

NEW_BELOW = 0.35
CHANGED_THROUGH = 0.75
MIN_PARAGRAPH_CHARS = 40
LABELS = ("NEW", "CHANGED", "UNCHANGED", "REMOVED")
DRIFT_COLUMNS = ["label", "similarity", "text", "side"]

_HEADING = re.compile(r"(?i)^item\s+1a\b")


def compare_risk_factors(current: str, prior: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compare this year's Item 1A paragraphs with last year's.

    Each current paragraph is NEW when its best TF-IDF cosine to last year is
    below 0.35, CHANGED from 0.35 through 0.75, and UNCHANGED above 0.75.
    A prior paragraph is REMOVED when its best match to this year is below 0.35.
    The counts dict has one entry for each label.
    """
    current_paragraphs = split_risk_paragraphs(current)
    prior_paragraphs = split_risk_paragraphs(prior)
    current_scores, prior_scores = _max_similarities(current_paragraphs, prior_paragraphs)
    rows: list[dict[str, object]] = []
    for text, score in zip(current_paragraphs, current_scores):
        rows.append(
            {
                "label": label_similarity(score),
                "similarity": score,
                "text": text,
                "side": "current",
            }
        )
    for text, score in zip(prior_paragraphs, prior_scores):
        if score >= NEW_BELOW:
            continue
        rows.append(
            {
                "label": "REMOVED",
                "similarity": score,
                "text": text,
                "side": "prior",
            }
        )
    frame = pd.DataFrame(rows, columns=DRIFT_COLUMNS)
    counts = {label: int((frame["label"] == label).sum()) if not frame.empty else 0 for label in LABELS}
    logger.debug("Risk drift counts %s", counts)
    return frame, counts


def split_risk_paragraphs(text: str) -> list[str]:
    """Split Item 1A text into paragraphs, dropping the section heading."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    chunks = re.split(r"\n\s*\n", cleaned) if "\n\n" in cleaned else cleaned.split("\n")
    paragraphs: list[str] = []
    for chunk in chunks:
        paragraph = " ".join(chunk.split())
        if len(paragraph) < MIN_PARAGRAPH_CHARS:
            continue
        if _HEADING.match(paragraph) and len(paragraph) < 80:
            continue
        paragraphs.append(paragraph)
    return paragraphs


def label_similarity(score: float) -> str:
    """Label one current paragraph from its best cosine similarity."""
    if score < NEW_BELOW:
        return "NEW"
    if score <= CHANGED_THROUGH:
        return "CHANGED"
    return "UNCHANGED"


def _max_similarities(
    current: list[str],
    prior: list[str],
) -> tuple[list[float], list[float]]:
    """Return each paragraph's best cosine against the other year."""
    if not current and not prior:
        return [], []
    if not prior:
        return [0.0] * len(current), []
    if not current:
        return [], [0.0] * len(prior)
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([*current, *prior])
    except ValueError:
        logger.warning("Risk paragraphs had no usable words after stop-word removal.")
        return [0.0] * len(current), [0.0] * len(prior)
    scores = cosine_similarity(matrix[: len(current)], matrix[len(current) :])
    current_best = [float(row.max()) if row.size else 0.0 for row in scores]
    prior_best = [float(scores[:, column].max()) if scores.shape[0] else 0.0 for column in range(scores.shape[1])]
    return current_best, prior_best
