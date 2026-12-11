"""Judge the same transcript twice with the sides swapped."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from src.agents.debate import SupportsGenerate
from src.agents.judge import JudgeOutcome, judge_debate
from src.agents.llm import LLMClient
from src.agents.schemas import AgentTurn, Side
from src.config import PROJECT_ROOT
from src.rag.evidence import EvidencePack

logger = logging.getLogger(__name__)

BIAS_PATH = PROJECT_ROOT / "data" / "position_bias.csv"
BIAS_COLUMNS = (
    "ticker",
    "winner_when_bull_is_a",
    "winner_when_bear_is_a",
    "agrees",
    "error",
)


@dataclass(frozen=True)
class DebateCase:
    """One finished debate the judge can score again."""

    ticker: str
    evidence: EvidencePack
    transcript: Sequence[AgentTurn]


@dataclass(frozen=True)
class BiasReport:
    """How often the real-side winner stays the same after the labels swap."""

    agreement_rate: float | None
    n: int
    n_agree: int
    rows: pd.DataFrame


def mapped_winner(outcome: JudgeOutcome) -> str:
    """Map a blinded A/B verdict back to bull, bear, or draw."""
    if outcome.verdict.winner == "draw":
        return "draw"
    side: Side = outcome.side_a if outcome.verdict.winner == "A" else outcome.side_b
    return side


def run_position_bias(
    tickers: Sequence[str] | None = None,
    *,
    llm: SupportsGenerate | None = None,
    load_case: Callable[[str], DebateCase] | None = None,
    output_path: Path | None = None,
) -> BiasReport:
    """Judge each transcript twice and write data/position_bias.csv.

    The first pass labels bull as Side A. The second pass labels bear as Side A.
    Agreement compares the real side that won, not the letter A or B.
    """
    names = _tickers(tickers)
    if llm is None:
        model: SupportsGenerate = cast(SupportsGenerate, LLMClient())
    else:
        model = llm
    loader = load_case if load_case is not None else _load_case
    rows = [_score_ticker(ticker, model, loader) for ticker in names]
    frame = pd.DataFrame(rows, columns=list(BIAS_COLUMNS))
    path = output_path if output_path is not None else BIAS_PATH
    _write(frame, path)
    logger.info("Wrote position-bias results for %s tickers to %s", len(frame), path)
    return summarize_bias(frame)


def summarize_bias(frame: pd.DataFrame) -> BiasReport:
    """Agreement rate over rows that finished both judge passes."""
    rows = frame.copy()
    if "agrees" not in rows.columns:
        rows["agrees"] = pd.NA
    else:
        rows["agrees"] = pd.to_numeric(rows["agrees"], errors="coerce")
    scored = rows.dropna(subset=["agrees"])
    n = int(len(scored))
    n_agree = int(scored["agrees"].sum()) if n else 0
    rate = (n_agree / n) if n else None
    return BiasReport(agreement_rate=rate, n=n, n_agree=n_agree, rows=rows)


def load_position_bias(path: Path | None = None) -> pd.DataFrame | None:
    """Read a saved position-bias table, or None when the file is missing."""
    return _read(path if path is not None else BIAS_PATH)


def _tickers(tickers: Sequence[str] | None) -> tuple[str, ...]:
    if tickers is None:
        from src.eval.backtest import DEFAULT_TICKERS

        return DEFAULT_TICKERS
    return tuple(ticker.strip().upper() for ticker in tickers)


def _score_ticker(
    ticker: str,
    llm: SupportsGenerate,
    loader: Callable[[str], DebateCase],
) -> dict[str, object]:
    try:
        case = loader(ticker)
        first = judge_debate(case.evidence, case.transcript, llm, temperature=0.0, side_a="bull")
        second = judge_debate(case.evidence, case.transcript, llm, temperature=0.0, side_a="bear")
        left = mapped_winner(first)
        right = mapped_winner(second)
        return {
            "ticker": case.ticker,
            "winner_when_bull_is_a": left,
            "winner_when_bear_is_a": right,
            "agrees": int(left == right),
            "error": "",
        }
    except Exception as exc:
        logger.exception("Position-bias check failed for %s", ticker)
        return {
            "ticker": ticker,
            "winner_when_bull_is_a": "",
            "winner_when_bear_is_a": "",
            "agrees": None,
            "error": str(exc),
        }


def _load_case(ticker: str) -> DebateCase:
    """Run the research pipeline once and keep the transcript for both judge passes."""
    from app.research import run_research
    from src.config import load_llm_settings

    settings = load_llm_settings()
    result = run_research(ticker, provider=settings.provider, rounds=3)
    return DebateCase(result.ticker, result.evidence, result.turns)


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _read(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, keep_default_na=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None


def main() -> int:
    """Score the default ticker list and write data/position_bias.csv."""
    from src.logging_config import configure_logging

    configure_logging()
    report = run_position_bias()
    rate = "n/a" if report.agreement_rate is None else f"{report.agreement_rate:.0%}"
    logger.info("Agreement rate %s on %s tickers (%s agreed)", rate, report.n, report.n_agree)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
