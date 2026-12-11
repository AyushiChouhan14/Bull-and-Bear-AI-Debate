"""Tests for Item 1A paragraph drift labels."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.risk_drift import LABELS, compare_risk_factors, label_similarity, split_risk_paragraphs

SUPPLIER = (
    "Our revenue depends on a single supplier for the main processor and a disruption "
    "at that supplier would reduce shipments of finished goods."
)
SUPPLIER_CHANGED = (
    "Our revenue depends on a single supplier for the main processor but we also sell "
    "services that do not use that processor."
)
CYBER = (
    "We face cybersecurity incidents that could expose customer data and interrupt "
    "our online store for several days."
)
RATES = (
    "Interest rates on our variable rate credit facility may increase and raise "
    "interest expense for the next several years."
)


def test_similarity_boundaries() -> None:
    """NEW is below 0.35, CHANGED runs through 0.75, and UNCHANGED is above that."""
    assert label_similarity(0.349) == "NEW"
    assert label_similarity(0.35) == "CHANGED"
    assert label_similarity(0.75) == "CHANGED"
    assert label_similarity(0.751) == "UNCHANGED"


def test_identical_paragraph_is_unchanged() -> None:
    """The same risk text matches itself and is not listed as removed."""
    frame, counts = compare_risk_factors(SUPPLIER, SUPPLIER)

    assert counts["UNCHANGED"] == 1
    assert counts["REMOVED"] == 0
    assert frame.iloc[0]["label"] == "UNCHANGED"
    assert frame.iloc[0]["similarity"] == pytest.approx(1.0)


def test_new_changed_and_removed_paragraphs() -> None:
    """A rewritten risk, a new risk, and a dropped risk get those labels."""
    current = "\n\n".join([SUPPLIER_CHANGED, RATES])
    prior = "\n\n".join(["Item 1A. Risk Factors", SUPPLIER, CYBER])
    frame, counts = compare_risk_factors(current, prior)
    labels = frame["label"].tolist()

    assert labels == ["CHANGED", "NEW", "REMOVED"]
    assert frame.loc[frame["label"] == "REMOVED", "text"].iloc[0] == CYBER
    assert frame.loc[frame["label"] == "REMOVED", "side"].iloc[0] == "prior"
    changed = frame.loc[frame["label"] == "CHANGED", "similarity"].iloc[0]
    assert 0.35 <= changed <= 0.75
    assert frame.loc[frame["label"] == "NEW", "similarity"].iloc[0] < 0.35
    assert counts == {"NEW": 1, "CHANGED": 1, "UNCHANGED": 0, "REMOVED": 1}
    assert set(counts) == set(LABELS)


def test_heading_is_not_a_risk_paragraph() -> None:
    """The Item 1A title is dropped and blank input yields no paragraphs."""
    text = "Item 1A. Risk Factors\n" + SUPPLIER
    assert split_risk_paragraphs(text) == [SUPPLIER]
    assert split_risk_paragraphs("   ") == []


def test_empty_filings_have_zero_counts() -> None:
    """Two empty sections return an empty frame and zero counts."""
    frame, counts = compare_risk_factors("", "")
    assert frame.empty
    assert list(frame.columns) == ["label", "similarity", "text", "side"]
    assert counts == {label: 0 for label in LABELS}
    assert isinstance(frame, pd.DataFrame)
