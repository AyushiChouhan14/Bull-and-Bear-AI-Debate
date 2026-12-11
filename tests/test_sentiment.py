"""Tests for Loughran-McDonald MD&A tone counts."""

from __future__ import annotations

import pytest

from src.analytics.sentiment import (
    FULL_DICTIONARY_URL,
    LEXICON_PATH,
    SentimentError,
    compare_mda_tone,
    load_lexicon,
    score_text,
)

# Ten tokens. Positive: profitable, gain, strong. Negative: adverse, loss, litigation.
# Litigious: litigation, claims. Uncertainty: none.
CURRENT = "Profitable gain was strong but adverse loss triggered litigation claims"
# Five tokens. Positive: profitable, gain, strong, success.
PRIOR = "Profitable gain was strong success"


def test_sample_word_list_documents_the_full_dictionary() -> None:
    """The bundled file is present and points at the Notre Dame master list."""
    text = LEXICON_PATH.read_text(encoding="utf-8")
    assert FULL_DICTIONARY_URL in text
    lexicon = load_lexicon(LEXICON_PATH)
    assert "profitable" in lexicon["positive"]
    assert "litigation" in lexicon["negative"]
    assert "litigation" in lexicon["litigious"]
    assert "may" in lexicon["uncertainty"]


def test_counts_per_thousand_words() -> None:
    """Rates match a hand count of the sample dictionary."""
    scores = score_text(CURRENT)
    assert scores["words"] == 10
    assert scores["positive_per_1000"] == pytest.approx(300)
    assert scores["negative_per_1000"] == pytest.approx(300)
    assert scores["litigious_per_1000"] == pytest.approx(200)
    assert scores["uncertainty_per_1000"] == pytest.approx(0)


def test_mda_tone_change_is_this_year_minus_last_year() -> None:
    """A more negative MD&A shows a positive change in the negative rate."""
    frame = compare_mda_tone(CURRENT, PRIOR).set_index("category")
    assert frame.loc["positive", "prior_per_1000"] == pytest.approx(800)
    assert frame.loc["positive", "current_per_1000"] == pytest.approx(300)
    assert frame.loc["positive", "change_per_1000"] == pytest.approx(-500)
    assert frame.loc["negative", "change_per_1000"] == pytest.approx(300)
    assert frame.loc["uncertainty", "change_per_1000"] == pytest.approx(0)


def test_punctuation_and_case_do_not_hide_dictionary_words() -> None:
    """MAY and a trailing period still count."""
    scores = score_text("Demand MAY decline.")
    assert scores["words"] == 3
    assert scores["uncertainty_per_1000"] == pytest.approx(1000 / 3)
    assert scores["negative_per_1000"] == pytest.approx(1000 / 3)


def test_missing_word_list_explains_where_to_download(tmp_path) -> None:
    """A missing file names the official dictionary URL."""
    with pytest.raises(SentimentError, match="sraf.nd.edu"):
        load_lexicon(tmp_path / "missing.csv")
