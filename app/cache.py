"""Streamlit caches for filings, analytics, and the embedding model."""

from __future__ import annotations

from io import StringIO
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import streamlit as st

from app.research import Dossier, ParsedFilings, RawFilings, analyze, fetch_filings, filing_sections
from src.analytics.ratios import MetricCard
from src.data.filing_parser import FilingSections, parse_filing_html
from src.rag.chunker import Chunk, chunk_sections
from src.rag.embedder import Embedder


@st.cache_resource(show_spinner=False)
def shared_embedder() -> Embedder:
    """Load the local embedding model once per server process."""
    return Embedder()


@st.cache_data(show_spinner=False)
def cached_fetch(ticker: str) -> RawFilings:
    """Download 10-K filings for this ticker once per process."""
    return fetch_filings(ticker)


def cached_parse(raw: RawFilings) -> ParsedFilings:
    """Parse filing HTML, reusing a cached split for the same documents."""
    current, prior = _cached_sections(raw.current_html, raw.prior_html)
    if not current.full_text.strip():
        from app.errors import ResearchError

        raise ResearchError(f"The latest filing for {raw.ticker} had no readable text.")
    return ParsedFilings(raw=raw, current=current, prior=prior)


def cached_embed(parsed: ParsedFilings) -> list[Chunk]:
    """Encode filing sections once, then rebuild the on-disk index from those vectors."""
    sections = filing_sections(
        parsed.raw.ticker,
        parsed.raw.current_form,
        parsed.raw.current_date,
        parsed.current,
    )
    if not sections:
        from app.errors import ResearchError

        raise ResearchError(f"The latest filing for {parsed.raw.ticker} had no sections to embed.")
    payload = _cached_vectors(
        parsed.raw.ticker,
        parsed.raw.current_form,
        parsed.raw.current_date,
        tuple((section.section, section.text) for section in sections),
    )
    chunks = [Chunk.model_validate(item) for item in payload["chunks"]]
    from src.rag.store import FaissStore

    store = FaissStore(parsed.raw.ticker, embedder=shared_embedder())
    store.build(chunks, _matrix(payload["vectors"]))
    return chunks


def cached_analyze(parsed: ParsedFilings) -> Dossier:
    """Reuse ratios, tone, risk drift, and prices for the same filing text."""
    payload = _cached_analytics(
        parsed.raw.ticker,
        parsed.raw.annual.to_json(orient="split", date_format="iso"),
        parsed.current.item_1a,
        parsed.prior.item_1a,
        parsed.current.item_7,
        parsed.prior.item_7,
    )
    return Dossier(
        parsed=parsed,
        ratios=pd.read_json(StringIO(payload["ratios"]), orient="split"),
        cards={card_id: MetricCard(**card) for card_id, card in payload["cards"].items()},
        prices=pd.read_json(StringIO(payload["prices"]), orient="split"),
        price_stats=payload["price_stats"],
        price_note=payload["price_note"],
        risk=pd.read_json(StringIO(payload["risk"]), orient="split"),
        risk_counts=payload["risk_counts"],
        sentiment=pd.read_json(StringIO(payload["sentiment"]), orient="split"),
    )


@st.cache_data(show_spinner=False)
def _cached_sections(current_html: str, prior_html: str) -> tuple[FilingSections, FilingSections]:
    current = parse_filing_html(current_html)
    if prior_html.strip():
        return current, parse_filing_html(prior_html)
    return current, FilingSections("", "", "", "", "", False)


@st.cache_data(show_spinner=False)
def _cached_vectors(
    ticker: str,
    form: str,
    filed: str,
    sections: tuple[tuple[str, str], ...],
) -> VectorCache:
    from src.rag.chunker import FilingSection

    chosen = [FilingSection(ticker, form, filed, name, text) for name, text in sections]
    chunks = chunk_sections(chosen)
    vectors = shared_embedder().encode([chunk.text for chunk in chunks], is_query=False)
    return {
        "chunks": [chunk.model_dump() for chunk in chunks],
        "vectors": vectors.tolist(),
    }


@st.cache_data(show_spinner=False)
def _cached_analytics(
    ticker: str,
    annual_json: str,
    current_risk: str,
    prior_risk: str,
    current_mda: str,
    prior_mda: str,
) -> AnalyticsCache:
    annual = pd.read_json(StringIO(annual_json), orient="split") if annual_json else pd.DataFrame()
    raw = RawFilings(ticker, "", "", "", "", "", "", "", annual)
    parsed = ParsedFilings(
        raw=raw,
        current=FilingSections("", current_risk, current_mda, "", current_mda or current_risk or "text", True),
        prior=FilingSections("", prior_risk, prior_mda, "", prior_mda or prior_risk, bool(prior_risk or prior_mda)),
    )
    dossier = analyze(parsed)
    return {
        "ratios": dossier.ratios.to_json(orient="split", date_format="iso"),
        "cards": {
            card_id: {"value": card.value, "period": card.period, "description": card.description}
            for card_id, card in dossier.cards.items()
        },
        "prices": dossier.prices.to_json(orient="split", date_format="iso"),
        "price_stats": dossier.price_stats,
        "price_note": dossier.price_note,
        "risk": dossier.risk.to_json(orient="split", date_format="iso"),
        "risk_counts": dossier.risk_counts,
        "sentiment": dossier.sentiment.to_json(orient="split", date_format="iso"),
    }


def _matrix(rows: list[list[float]]) -> np.ndarray:
    """Rebuild the embedding matrix that was stored as nested lists."""
    return np.asarray(rows, dtype=np.float32)


class VectorCache(TypedDict):
    """JSON-safe chunks and embedding rows kept by Streamlit's cache."""

    chunks: list[dict[str, Any]]
    vectors: list[list[float]]


class AnalyticsCache(TypedDict):
    """JSON-safe dossier kept by Streamlit's cache."""

    ratios: str
    cards: dict[str, dict[str, Any]]
    prices: str
    price_stats: dict[str, float | None]
    price_note: str
    risk: str
    risk_counts: dict[str, int]
    sentiment: str
