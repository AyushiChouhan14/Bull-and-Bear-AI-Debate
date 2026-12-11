"""Score verdicts on the latest 10-K filing date against the next 90 days."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.agents.judge import JudgeOutcome
from src.config import PROJECT_ROOT
from src.data.prices import PriceError

logger = logging.getLogger(__name__)

FORWARD_DAYS = 90
WINDOW_SLACK_DAYS = 10
RESULTS_PATH = PROJECT_ROOT / "data" / "results.csv"
RESULTS_COLUMNS = (
    "ticker",
    "filing_date",
    "verdict",
    "confidence",
    "forward_return_90d",
    "hit",
    "error",
)

# Large companies with a 10-K. This is a research list, not a recommendation.
DEFAULT_TICKERS: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "JPM",
    "JNJ",
    "XOM",
    "UNH",
    "V",
    "PG",
    "HD",
    "MA",
    "COST",
    "AVGO",
    "PEP",
    "KO",
    "CSCO",
    "WMT",
)

_VERDICT_SCORE = {"bull": 1.0, "draw": 0.0, "bear": -1.0}


@dataclass(frozen=True)
class BacktestSummary:
    """Hit rate, group averages, and correlation for one results table."""

    n: int
    n_with_return: int
    n_scored: int
    hit_rate: float | None
    bull_avg_return: float | None
    bear_avg_return: float | None
    correlation: float | None
    rows: pd.DataFrame


def forward_return(prices: pd.DataFrame, filing_date: str, *, days: int = FORWARD_DAYS) -> float | None:
    """Close-to-close return from the first session on or after the filing date.

    The exit is the last close on or before that entry plus `days` calendar days.
    If that close is more than 10 days short of the horizon, the window is incomplete
    and the return is missing.
    """
    frame = _as_prices(prices)
    if frame.empty:
        return None
    filed = pd.Timestamp(filing_date)
    if filed.tzinfo is not None:
        filed = filed.tz_localize(None)
    after = frame[frame["date"] >= filed]
    if after.empty:
        return None
    entry_date = after.iloc[0]["date"]
    entry = float(after.iloc[0]["close"])
    if not math.isfinite(entry) or entry <= 0:
        return None
    horizon = entry_date + pd.Timedelta(days=days)
    window = frame[(frame["date"] >= entry_date) & (frame["date"] <= horizon)]
    if len(window) < 2:
        return None
    last = window.iloc[-1]
    if int((horizon - last["date"]).days) > WINDOW_SLACK_DAYS:
        return None
    exit_px = float(last["close"])
    if not math.isfinite(exit_px):
        return None
    return exit_px / entry - 1


def directional_hit(verdict: str, forward: float | None) -> float | None:
    """1 when the verdict matches the sign of the return. Draws are not scored."""
    if forward is None or (isinstance(forward, float) and math.isnan(forward)):
        return None
    if verdict == "bull":
        return 1.0 if forward > 0 else 0.0
    if verdict == "bear":
        return 1.0 if forward < 0 else 0.0
    return None


def run_backtest(
    tickers: Sequence[str] | None = None,
    *,
    research: Callable[[str], tuple[str, JudgeOutcome]] | None = None,
    price_history: Callable[[str, str], pd.DataFrame] | None = None,
    output_path: Path | None = None,
) -> BacktestSummary:
    """Run each ticker as of its latest 10-K and write data/results.csv.

    `research` returns the filing date and the judge outcome. The default runs
    the full pipeline. `price_history` returns daily closes; the default asks
    yfinance for the window around that filing date. One failed ticker is stored
    with an error and does not stop the rest.
    """
    names = DEFAULT_TICKERS if tickers is None else tuple(ticker.strip().upper() for ticker in tickers)
    if research is None:
        from src.config import load_llm_settings

        load_llm_settings()
        research = _pipeline
    prices = price_history if price_history is not None else download_forward_prices
    rows = [_score_ticker(ticker, research, prices) for ticker in names]
    frame = pd.DataFrame(rows, columns=list(RESULTS_COLUMNS))
    path = output_path if output_path is not None else RESULTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    logger.info("Wrote backtest results for %s tickers to %s", len(frame), path)
    return summarize_backtest(frame)


def summarize_backtest(frame: pd.DataFrame) -> BacktestSummary:
    """Hit rate, bull and bear average returns, and Pearson correlation.

    A bull hit is a positive 90-day return. A bear hit is a negative return.
    Draws and missing windows are left out of the hit rate and the group averages.
    Correlation uses bull = +1, draw = 0, bear = -1 against the forward return.
    """
    rows = frame.copy()
    for column in RESULTS_COLUMNS:
        if column not in rows.columns:
            rows[column] = pd.NA
    rows["verdict"] = _clean_verdict(rows["verdict"])
    rows["forward_return_90d"] = pd.to_numeric(rows["forward_return_90d"], errors="coerce")
    rows["hit"] = pd.to_numeric(rows["hit"], errors="coerce")
    scored = rows["hit"].dropna()
    with_return = rows.dropna(subset=["forward_return_90d"])
    usable = with_return.copy()
    usable["score"] = usable["verdict"].map(_VERDICT_SCORE)
    usable = usable.dropna(subset=["score"])
    correlation = None
    if len(usable) >= 2:
        value = usable["score"].corr(usable["forward_return_90d"])
        if value is not None and not pd.isna(value):
            correlation = float(value)
    return BacktestSummary(
        n=int(len(rows)),
        n_with_return=int(rows["forward_return_90d"].notna().sum()),
        n_scored=int(len(scored)),
        hit_rate=float(scored.mean()) if len(scored) else None,
        bull_avg_return=_group_mean(rows, "bull"),
        bear_avg_return=_group_mean(rows, "bear"),
        correlation=correlation,
        rows=rows,
    )


def load_results(path: Path | None = None) -> pd.DataFrame | None:
    """Read data/results.csv, or None when the file is missing or unreadable."""
    target = path if path is not None else RESULTS_PATH
    if not target.is_file():
        return None
    try:
        return pd.read_csv(target, keep_default_na=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning("Could not read %s: %s", target, exc)
        return None


def download_forward_prices(ticker: str, filing_date: str, *, days: int = FORWARD_DAYS) -> pd.DataFrame:
    """Daily closes from the filing date through the 90-day horizon, via yfinance."""
    import yfinance as yf

    from src.data.prices import _normalize

    filed = pd.Timestamp(filing_date)
    start = filed.strftime("%Y-%m-%d")
    end = (filed + pd.Timedelta(days=days + 16)).strftime("%Y-%m-%d")
    history = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True, actions=False)
    if history is None or getattr(history, "empty", True):
        raise PriceError(f"No daily prices returned for {ticker}.")
    return _normalize(history, ticker)


def _score_ticker(
    ticker: str,
    research: Callable[[str], tuple[str, JudgeOutcome]],
    price_history: Callable[[str, str], pd.DataFrame],
) -> dict[str, object]:
    try:
        filing_date, outcome = research(ticker)
        prices = price_history(ticker, filing_date)
        returned = forward_return(prices, filing_date)
        verdict = _mapped_winner(outcome)
        hit = directional_hit(verdict, returned)
        return {
            "ticker": ticker,
            "filing_date": filing_date,
            "verdict": verdict,
            "confidence": float(outcome.verdict.confidence),
            "forward_return_90d": returned if returned is not None else math.nan,
            "hit": hit if hit is not None else math.nan,
            "error": "",
        }
    except Exception as exc:
        logger.exception("Backtest failed for %s", ticker)
        return {
            "ticker": ticker,
            "filing_date": "",
            "verdict": "",
            "confidence": math.nan,
            "forward_return_90d": math.nan,
            "hit": math.nan,
            "error": str(exc),
        }


def _pipeline(ticker: str) -> tuple[str, JudgeOutcome]:
    """Debate the latest 10-K and return its filing date plus the judge outcome."""
    from app.research import run_research
    from src.config import load_llm_settings

    settings = load_llm_settings()
    result = run_research(ticker, provider=settings.provider, rounds=3)
    return result.dossier.parsed.raw.current_date, result.outcome


def _mapped_winner(outcome: JudgeOutcome) -> str:
    if outcome.verdict.winner == "draw":
        return "draw"
    side = outcome.side_a if outcome.verdict.winner == "A" else outcome.side_b
    return side


def _as_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if prices is None or prices.empty or "date" not in prices.columns or "close" not in prices.columns:
        return pd.DataFrame(columns=["date", "close"])
    frame = prices.loc[:, ["date", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if getattr(frame["date"].dt, "tz", None) is not None:
        frame["date"] = frame["date"].dt.tz_convert(None)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    return frame.drop_duplicates("date", keep="last").reset_index(drop=True)


def _group_mean(frame: pd.DataFrame, verdict: str) -> float | None:
    subset = frame.loc[frame["verdict"] == verdict, "forward_return_90d"].dropna()
    if subset.empty:
        return None
    return float(subset.mean())


def _clean_verdict(values: pd.Series) -> pd.Series:
    cleaned = values.fillna("").astype(str).str.strip().str.lower()
    return cleaned.mask(cleaned.isin(["", "nan", "none"]), "")


def main() -> int:
    """Backtest the default ticker list and write data/results.csv."""
    from src.logging_config import configure_logging

    configure_logging()
    summary = run_backtest()
    hit = "n/a" if summary.hit_rate is None else f"{summary.hit_rate:.0%}"
    logger.info(
        "Hit rate %s on %s scored rows. Bull avg %s, bear avg %s, correlation %s.",
        hit,
        summary.n_scored,
        summary.bull_avg_return,
        summary.bear_avg_return,
        summary.correlation,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
