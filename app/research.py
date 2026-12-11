"""Fetch filings, build the evidence pack, and run the debate."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from app.errors import ResearchError
from src.agents.debate import SupportsGenerate, run_debate
from src.agents.judge import JudgeOutcome, judge_debate
from src.agents.llm import LLMClient
from src.agents.schemas import AgentTurn
from src.agents.verifier import VerificationReport, verify_debate
from src.analytics.ratios import MetricCard, compute_ratios
from src.analytics.risk_drift import compare_risk_factors
from src.analytics.sentiment import compare_mda_tone
from src.config import load_llm_settings
from src.data.filing_parser import FilingSections, parse_filing_html
from src.data.prices import PriceError, get_price_history
from src.data.sec_client import (
    download_filing_html,
    extract_annual_facts,
    get_company_facts,
    get_filings,
    ticker_to_cik,
)
from src.rag.chunker import Chunk, FilingSection, chunk_sections
from src.rag.embedder import Embedder
from src.rag.evidence import DEFAULT_QUERIES, EvidencePack, build_evidence_pack
from src.rag.store import INDEX_NAME, FaissStore

logger = logging.getLogger(__name__)

_TICKER = re.compile(r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$")
Step = Callable[[str], None]
PriceLoader = Callable[[str], tuple[pd.DataFrame, dict[str, float | None]]]


@dataclass(frozen=True)
class ResearchSources:
    """Network calls used by the pipeline. Tests replace these."""

    ticker_to_cik: Callable[[str], str] = ticker_to_cik
    get_filings: Callable[..., pd.DataFrame] = get_filings
    download_filing_html: Callable[[str], str] = download_filing_html
    get_company_facts: Callable[[str], dict] = get_company_facts
    get_price_history: PriceLoader = get_price_history


@dataclass
class RawFilings:
    """Downloaded 10-K documents and annual facts for one ticker."""

    ticker: str
    cik: str
    current_form: str
    current_date: str
    current_html: str
    prior_form: str
    prior_date: str
    prior_html: str
    annual: pd.DataFrame
    filings_note: str = ""


@dataclass
class ParsedFilings:
    """Item text split out of the downloaded filings."""

    raw: RawFilings
    current: FilingSections
    prior: FilingSections


@dataclass
class Dossier:
    """Analytics for the dashboard and the evidence pack."""

    parsed: ParsedFilings
    ratios: pd.DataFrame
    cards: dict[str, MetricCard]
    prices: pd.DataFrame
    price_stats: dict[str, float | None]
    price_note: str
    risk: pd.DataFrame
    risk_counts: dict[str, int]
    sentiment: pd.DataFrame


@dataclass
class ResearchResult:
    """Everything the Streamlit pages render after Run."""

    ticker: str
    provider: str
    rounds: int
    dossier: Dossier
    evidence: EvidencePack
    turns: list[AgentTurn]
    outcome: JudgeOutcome
    verification: VerificationReport
    filings_note: str = ""
    price_note: str = ""


def run_research(
    ticker: str,
    *,
    provider: str,
    rounds: int,
    llm: SupportsGenerate | None = None,
    embedder: Embedder | None = None,
    embedder_fn: Callable[[], Embedder] | None = None,
    cache_dir: Path | None = None,
    sources: ResearchSources | None = None,
    on_step: Step | None = None,
    fetch_fn: Callable[[str], RawFilings] | None = None,
    parse_fn: Callable[[RawFilings], ParsedFilings] | None = None,
    embed_fn: Callable[[ParsedFilings], list[Chunk]] | None = None,
    analyze_fn: Callable[[ParsedFilings], Dossier] | None = None,
) -> ResearchResult:
    """Run fetching, parsing, embedding, analyzing, debating, and judging."""
    symbol = _clean_ticker(ticker)
    selected = sources or ResearchSources()
    if llm is None:
        load_llm_settings(provider=provider)
    _step(on_step, "Fetching filings")
    raw = fetch_filings(symbol, selected) if fetch_fn is None else fetch_fn(symbol)
    _step(on_step, "Parsing")
    parsed = parse_filings(raw) if parse_fn is None else parse_fn(raw)
    _step(on_step, "Embedding")
    chunks = embed_chunks(parsed, embedder=embedder, cache_dir=cache_dir) if embed_fn is None else embed_fn(parsed)
    _step(on_step, "Analyzing")
    dossier = analyze(parsed, selected.get_price_history) if analyze_fn is None else analyze_fn(parsed)
    query_embedder = embedder if embedder is not None else (embedder_fn() if embedder_fn is not None else None)
    evidence = evidence_pack(dossier, chunks, embedder=query_embedder, cache_dir=cache_dir)
    if llm is None:
        model: SupportsGenerate = cast(SupportsGenerate, LLMClient(load_llm_settings(provider=provider)))
    else:
        model = llm
    _step(on_step, "Debating")
    turns = run_debate(evidence, model, rounds=rounds)
    _step(on_step, "Judging")
    outcome = judge_debate(evidence, turns, model)
    verification = verify_debate(evidence, turns)
    logger.info("Finished research for %s (%s rounds, %s)", symbol, rounds, provider)
    return ResearchResult(
        ticker=symbol,
        provider=provider,
        rounds=rounds,
        dossier=dossier,
        evidence=evidence,
        turns=turns,
        outcome=outcome,
        verification=verification,
        filings_note=raw.filings_note,
        price_note=dossier.price_note,
    )


def fetch_filings(ticker: str, sources: ResearchSources | None = None) -> RawFilings:
    """Download the latest 10-K filings and annual XBRL facts."""
    selected = sources or ResearchSources()
    symbol = _clean_ticker(ticker)
    cik = selected.ticker_to_cik(symbol)
    filings = selected.get_filings(cik, ("10-K", "10-K/A"), 4)
    if filings is None or filings.empty:
        raise ResearchError(f"No 10-K filings were found for {symbol}.")
    current = filings.iloc[0]
    prior = filings.iloc[1] if len(filings) > 1 else None
    note = ""
    if prior is None:
        note = f"Only one 10-K was found for {symbol}, so year-over-year text comparisons have no prior year."
    prior_html = "" if prior is None else selected.download_filing_html(str(prior["url"]))
    return RawFilings(
        ticker=symbol,
        cik=cik,
        current_form=str(current["form"]),
        current_date=str(current["filingDate"]),
        current_html=selected.download_filing_html(str(current["url"])),
        prior_form="" if prior is None else str(prior["form"]),
        prior_date="" if prior is None else str(prior["filingDate"]),
        prior_html=prior_html,
        annual=extract_annual_facts(selected.get_company_facts(cik)),
        filings_note=note,
    )


def parse_filings(raw: RawFilings) -> ParsedFilings:
    """Split the current and prior 10-K HTML into Items."""
    current = parse_filing_html(raw.current_html)
    if not current.full_text.strip():
        raise ResearchError(f"The latest filing for {raw.ticker} had no readable text.")
    prior = parse_filing_html(raw.prior_html) if raw.prior_html.strip() else _empty_sections()
    return ParsedFilings(raw=raw, current=current, prior=prior)


def analyze(parsed: ParsedFilings, price_history: PriceLoader | None = None) -> Dossier:
    """Compute ratios, risk drift, MD&A tone, and cached prices."""
    ratios, cards = compute_ratios(parsed.raw.annual)
    risk, counts = compare_risk_factors(parsed.current.item_1a, parsed.prior.item_1a)
    sentiment = compare_mda_tone(parsed.current.item_7, parsed.prior.item_7)
    loader = get_price_history if price_history is None else price_history
    try:
        prices, stats = loader(parsed.raw.ticker)
        note = ""
    except PriceError as exc:
        logger.warning("Prices unavailable for %s: %s", parsed.raw.ticker, exc)
        prices = pd.DataFrame(columns=["date", "close"])
        stats = {"one_year_return": None, "volatility": None, "max_drawdown": None}
        note = str(exc)
    return Dossier(
        parsed=parsed,
        ratios=ratios,
        cards=cards,
        prices=prices,
        price_stats=stats,
        price_note=note,
        risk=risk,
        risk_counts=counts,
        sentiment=sentiment,
    )


def embed_chunks(
    parsed: ParsedFilings,
    embedder: Embedder | None = None,
    cache_dir: Path | None = None,
) -> list[Chunk]:
    """Chunk the latest 10-K and write its FAISS index."""
    raw = parsed.raw
    sections = filing_sections(raw.ticker, raw.current_form, raw.current_date, parsed.current)
    if not sections:
        raise ResearchError(f"The latest filing for {raw.ticker} had no sections to embed.")
    chunks = chunk_sections(sections)
    store = _store(raw.ticker, embedder, cache_dir)
    store.build(chunks)
    return chunks


def evidence_pack(
    dossier: Dossier,
    chunks: list[Chunk],
    embedder: Embedder | None = None,
    cache_dir: Path | None = None,
) -> EvidencePack:
    """Search the filing index and merge the hits with metrics and risk highlights."""
    raw = dossier.parsed.raw
    store = _store(raw.ticker, embedder, cache_dir)
    if not (store.directory / INDEX_NAME).is_file():
        store.build(chunks)
    return build_evidence_pack(
        raw.ticker,
        DEFAULT_QUERIES,
        metric_cards=dossier.cards,
        risk_drift=dossier.risk,
        store=store,
        cache_dir=cache_dir,
    )


def _store(ticker: str, embedder: Embedder | None, cache_dir: Path | None) -> FaissStore:
    model = embedder if embedder is not None else Embedder()
    return FaissStore(ticker, cache_dir=cache_dir, embedder=model)


def filing_sections(ticker: str, form: str, filed: str, sections: FilingSections) -> list[FilingSection]:
    """Items 1, 1A, 7, and 7A, or the full text when those headings are missing."""
    chosen = [
        FilingSection(ticker, form, filed, name, text)
        for name, text in (
            ("item_1", sections.item_1),
            ("item_1a", sections.item_1a),
            ("item_7", sections.item_7),
            ("item_7a", sections.item_7a),
        )
        if text.strip()
    ]
    if chosen:
        return chosen
    if sections.full_text.strip():
        return [FilingSection(ticker, form, filed, "filing", sections.full_text)]
    return []


def _empty_sections() -> FilingSections:
    return FilingSections("", "", "", "", "", False)


def _clean_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not _TICKER.fullmatch(symbol):
        raise ResearchError("Enter a ticker symbol such as AAPL.")
    return symbol


def _step(on_step: Step | None, name: str) -> None:
    logger.info(name)
    if on_step is not None:
        on_step(name)
