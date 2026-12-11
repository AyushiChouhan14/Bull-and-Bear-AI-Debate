"""Tests for filing HTML cleanup and 10-K item splits."""

from pathlib import Path

from src.data.filing_parser import parse_filing_html

FIXTURES = Path(__file__).parent / "fixtures"


def test_sample_10k_splits_items_and_skips_table_of_contents() -> None:
    """Body headings win over the short table-of-contents lines."""
    html = (FIXTURES / "sample_10k.html").read_text(encoding="utf-8")
    sections = parse_filing_html(html)

    assert sections.headings_found is True
    assert "secretScript" not in sections.full_text
    assert "hidden xbrl fact" not in sections.full_text
    assert "We sell widgets across many countries." in sections.item_1
    assert "Business 1" not in sections.item_1
    assert "Supply chain" not in sections.item_1
    assert "Supply chain concentration is the main risk." in sections.item_1a
    assert "None." not in sections.item_1a
    assert "Revenue increased because widget demand grew." in sections.item_7
    assert "Interest rate risk" not in sections.item_7
    assert "Interest rate risk is hedged." in sections.item_7a
    assert "See the consolidated statements." not in sections.item_7a


def test_missing_headings_keep_the_full_text() -> None:
    """A document without Item headings returns empty sections and the cleaned text."""
    html = (FIXTURES / "no_headings.html").read_text(encoding="utf-8")
    sections = parse_filing_html(html)

    assert sections.headings_found is False
    assert sections.item_1 == ""
    assert sections.item_1a == ""
    assert sections.item_7 == ""
    assert sections.item_7a == ""
    assert "This quarterly update has no item headings." in sections.full_text
    assert "secret" not in sections.full_text
