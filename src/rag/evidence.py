"""Evidence pack: retrieved filing chunks plus metric cards and risk highlights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.analytics.ratios import CARD_IDS, MetricCard
from src.rag.store import FaissStore, SearchHit

DEFAULT_K = 4
HIGHLIGHT_LABELS = {"NEW", "CHANGED", "REMOVED"}

# Short theme names expand into the passage the retriever should look for.
THEME_QUERIES = {
    "growth": "revenue growth sales expansion demand outlook",
    "moat": "competitive advantage brand switching costs network effects moat",
    "margins": "operating margin gross margin profitability",
    "cash flow": "operating cash flow free cash flow liquidity",
    "guidance": "outlook guidance forecast management expectations",
    "risks": "risk factors material risks uncertainties",
    "litigation": "litigation lawsuit legal proceedings plaintiff",
    "debt": "debt leverage borrowings interest expense",
    "competition": "competition competitors market share pricing pressure",
    "margin pressure": "margin pressure cost inflation declining margins",
    "customer concentration": "customer concentration major customer dependence",
}
BULL_THEMES = ("growth", "moat", "margins", "cash flow", "guidance")
BEAR_THEMES = (
    "risks",
    "litigation",
    "debt",
    "competition",
    "margin pressure",
    "customer concentration",
)
DEFAULT_QUERIES: dict[str, tuple[str, ...]] = {
    "bull": BULL_THEMES,
    "bear": BEAR_THEMES,
}


class EvidenceItem(BaseModel):
    """A citable chunk, metric, or risk highlight."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    kind: Literal["chunk", "metric", "risk"]
    text: str
    ticker: str = ""
    form: str = ""
    filing_date: str = ""
    section: str = ""
    side: str = ""
    score: float | None = None


class EvidencePack(BaseModel):
    """Everything the bull, bear, and judge may cite."""

    model_config = ConfigDict(frozen=True)

    ticker: str
    items: list[EvidenceItem]

    @model_validator(mode="after")
    def ids_are_unique(self) -> EvidencePack:
        """Reject a pack that would make two items share a citation id."""
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Evidence item ids must be unique.")
        return self


def build_evidence_pack(
    ticker: str,
    queries_by_side: Mapping[str, Sequence[str]],
    *,
    k: int = DEFAULT_K,
    metric_cards: Mapping[str, MetricCard] | None = None,
    risk_drift: pd.DataFrame | None = None,
    store: FaissStore | None = None,
    cache_dir: Path | None = None,
) -> EvidencePack:
    """Retrieve bull and bear passages and merge them with metrics and risk highlights.

    Theme names such as "growth" or "litigation" are expanded into search phrases.
    Pass DEFAULT_QUERIES to search the standard bull and bear themes.
    Chunk ids stay E1, E2, ... Metric ids look like M:revenue_growth_yoy.
    Risk highlights that are NEW, CHANGED, or REMOVED are numbered R1, R2, ...
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker is empty.")
    index = store if store is not None else FaissStore(symbol, cache_dir=cache_dir)
    items = _chunk_items(index, queries_by_side, k)
    items.extend(_metric_items(metric_cards or {}))
    items.extend(_risk_items(risk_drift))
    return EvidencePack(ticker=symbol, items=items)


def resolve_query(query: str) -> str:
    """Turn a short theme name into a retrieval phrase. Other text is used as written."""
    cleaned = query.strip()
    return THEME_QUERIES.get(cleaned.lower(), cleaned)


def _chunk_items(
    store: FaissStore,
    queries_by_side: Mapping[str, Sequence[str]],
    k: int,
) -> list[EvidenceItem]:
    found: dict[str, EvidenceItem] = {}
    order: list[str] = []
    for side, queries in queries_by_side.items():
        for query in queries:
            text = resolve_query(str(query))
            if not text:
                continue
            for hit in store.search(text, k):
                chunk_id = hit.chunk.chunk_id
                if chunk_id not in found:
                    found[chunk_id] = _chunk_item(hit, side)
                    order.append(chunk_id)
                    continue
                current = found[chunk_id]
                sides = {part for part in current.side.split(",") if part}
                sides.add(side)
                score = hit.score if current.score is None else max(current.score, hit.score)
                found[chunk_id] = current.model_copy(update={"side": _side_label(sides), "score": score})
    return [found[chunk_id] for chunk_id in order]


def _chunk_item(hit: SearchHit, side: str) -> EvidenceItem:
    chunk = hit.chunk
    return EvidenceItem(
        id=chunk.chunk_id,
        kind="chunk",
        text=chunk.text,
        ticker=chunk.ticker,
        form=chunk.form,
        filing_date=chunk.filing_date,
        section=chunk.section,
        side=side,
        score=hit.score,
    )


def _metric_items(cards: Mapping[str, MetricCard]) -> list[EvidenceItem]:
    ordered = [card_id for card_id in CARD_IDS if card_id in cards]
    ordered.extend(card_id for card_id in cards if card_id not in ordered)
    items: list[EvidenceItem] = []
    for card_id in ordered:
        card = cards[card_id]
        if card.value is None:
            continue
        items.append(
            EvidenceItem(
                id=f"M:{card_id}",
                kind="metric",
                text=card.description,
                side="metric",
            )
        )
    return items


def _risk_items(risk_drift: pd.DataFrame | None) -> list[EvidenceItem]:
    if risk_drift is None or risk_drift.empty:
        return []
    items: list[EvidenceItem] = []
    for record in risk_drift.to_dict(orient="records"):
        label = str(record.get("label") or "")
        if label not in HIGHLIGHT_LABELS:
            continue
        text = str(record.get("text") or "").strip()
        if not text:
            continue
        number = len(items) + 1
        similarity = record.get("similarity")
        if _missing(similarity):
            detail = f"{label}: {text}"
        else:
            detail = f"{label} ({float(similarity):.2f}): {text}"
        items.append(EvidenceItem(id=f"R{number}", kind="risk", text=detail, side="risk"))
    return items


def _side_label(sides: set[str]) -> str:
    if sides == {"bull", "bear"}:
        return "both"
    return ",".join(sorted(sides))


def _missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
