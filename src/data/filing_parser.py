"""Convert filing HTML to clean text and split it into Items."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

# 1A and 7A are listed before 1 and 7 so a reader can see the more specific headings.
# Matching uses the patterns independently, so list order does not change the split.
_TARGETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "item_1a",
        re.compile(r"(?im)^[ \t]*item\s+1a(?![0-9a-z])[\.\:\-\s]+risk\s+factors\b"),
    ),
    (
        "item_1",
        re.compile(r"(?im)^[ \t]*item\s+1(?![0-9a-z])[\.\:\-\s]+business\b"),
    ),
    (
        "item_7a",
        re.compile(r"(?im)^[ \t]*item\s+7a(?![0-9a-z])[\.\:\-\s]+quantitative\b"),
    ),
    (
        "item_7",
        re.compile(
            r"(?im)^[ \t]*item\s+7(?![0-9a-z])[\.\:\-\s]+management(?:['’]s)?\s+discussion\b"
        ),
    ),
)
_ANY_ITEM = re.compile(r"(?im)^[ \t]*item\s+\d+[a-z]?(?=[\.\:\-\s]|$)")


@dataclass(frozen=True)
class FilingSections:
    """Cleaned 10-K text and the four Items the research flow uses."""

    item_1: str
    item_1a: str
    item_7: str
    item_7a: str
    full_text: str
    headings_found: bool


def html_to_text(html: str) -> str:
    """Return visible filing text with scripts, styles, and hidden nodes removed."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()
    hidden = [
        tag
        for tag in soup.find_all(style=True)
        if "display" in str(tag.get("style", "")).lower() and "none" in str(tag.get("style", "")).lower()
    ]
    for tag in hidden:
        tag.decompose()
    raw = soup.get_text(separator="\n")
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def split_10k_items(text: str) -> FilingSections:
    """Split cleaned 10-K text into Items 1, 1A, 7, and 7A.

    When the same heading appears in the table of contents and the body, the
    longer section is kept. If none of the four headings are present, the
    items are empty and full_text still holds the document.
    """
    found = _longest_sections(text)
    return FilingSections(
        item_1=found.get("item_1", ""),
        item_1a=found.get("item_1a", ""),
        item_7=found.get("item_7", ""),
        item_7a=found.get("item_7a", ""),
        full_text=text,
        headings_found=bool(found),
    )


def parse_filing_html(html: str) -> FilingSections:
    """Clean filing HTML and split a 10-K into Items 1, 1A, 7, and 7A."""
    return split_10k_items(html_to_text(html))


def _longest_sections(text: str) -> dict[str, str]:
    """Choose the longest span for each target heading."""
    boundaries = [match.start() for match in _ANY_ITEM.finditer(text)]
    chosen: dict[str, str] = {}
    for key, pattern in _TARGETS:
        best = ""
        for match in pattern.finditer(text):
            later = [pos for pos in boundaries if pos > match.start()]
            end = later[0] if later else len(text)
            section = text[match.start() : end].strip()
            if len(section) > len(best):
                best = section
        if best:
            chosen[key] = best
    return chosen
