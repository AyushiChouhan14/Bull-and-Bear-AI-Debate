"""Cached yfinance price wrapper."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

# #region agent log
def _agent_dbg(message: str, data: dict[str, object], hypothesis_id: str) -> None:
    try:
        import json
        import sys
        import time
        from pathlib import Path

        payload = {
            "sessionId": "053e82",
            "timestamp": int(time.time() * 1000),
            "location": "src/data/prices.py",
            "message": message,
            "data": data,
            "hypothesisId": hypothesis_id,
            "runId": "pre",
        }
        with open("/Users/ayush/Desktop/Bull vs Bear AI Debate/.cursor/debug-053e82.log", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
        _ = sys
        _ = Path
    except Exception:
        pass
# #endregion

try:
    import yfinance as yf
except ModuleNotFoundError:
    # #region agent log
    import sys
    from pathlib import Path

    _venv_yf = Path(__file__).resolve().parents[2] / "venv" / "lib" / "python3.11" / "site-packages" / "yfinance" / "__init__.py"
    _agent_dbg(
        "yfinance import failed",
        {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "version": sys.version.split()[0],
            "venv_yfinance_exists": _venv_yf.is_file(),
        },
        "A",
    )
    # #endregion
    raise ModuleNotFoundError(
        "yfinance is not installed for "
        + sys.executable
        + ". From the project folder run: ./venv/bin/python -m src.eval.backtest"
    ) from None
else:
    # #region agent log
    import sys

    _agent_dbg(
        "yfinance import ok",
        {"executable": sys.executable, "prefix": sys.prefix, "version": sys.version.split()[0]},
        "B",
    )
    # #endregion

from src.config import CACHE_DIR

logger = logging.getLogger(__name__)

PERIOD = "5y"
TRADING_DAYS = 252
_TICKER = re.compile(r"^[A-Za-z0-9.\-]+$")


class PriceError(RuntimeError):
    """Raised when daily prices cannot be loaded for a ticker."""


def get_price_history(
    ticker: str,
    *,
    cache_dir: Path | None = None,
    fetcher: Callable[[str], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Return five years of daily closes and summary stats.

    The second item has one_year_return, volatility, and max_drawdown.
    Volatility is the annualized standard deviation of daily log returns.
    Max drawdown is negative when the price fell from a peak. Adjusted closes
    are cached under data/cache.
    """
    symbol = _clean_ticker(ticker)
    directory = CACHE_DIR if cache_dir is None else cache_dir
    path = directory / f"prices-{symbol}-5y.csv"
    cached = _read_cache(path)
    if cached is not None:
        logger.debug("Price cache hit %s", symbol)
        return cached, price_stats(cached)
    raw = (_fetch_yfinance if fetcher is None else fetcher)(symbol)
    prices = _normalize(raw, symbol)
    _write_cache(path, prices)
    logger.info("Fetched %s daily prices for %s", len(prices), symbol)
    return prices, price_stats(prices)


def price_stats(prices: pd.DataFrame) -> dict[str, float | None]:
    """Compute one-year return, annualized volatility, and max drawdown."""
    frame = prices.sort_values("date")
    closes = frame["close"].astype(float)
    dates = pd.to_datetime(frame["date"])
    if closes.empty:
        return {"one_year_return": None, "volatility": None, "max_drawdown": None}
    one_year = _one_year_return(dates, closes)
    volatility = _volatility(closes)
    drawdown = closes / closes.cummax() - 1
    return {
        "one_year_return": one_year,
        "volatility": volatility,
        "max_drawdown": float(drawdown.min()),
    }


def _one_year_return(dates: pd.Series, closes: pd.Series) -> float | None:
    cutoff = dates.iloc[-1] - pd.Timedelta(days=365)
    prior = closes[dates <= cutoff]
    if prior.empty:
        return None
    base = float(prior.iloc[-1])
    last = float(closes.iloc[-1])
    if base <= 0:
        return None
    return last / base - 1


def _volatility(closes: pd.Series) -> float | None:
    shifted = closes.shift(1)
    usable = (closes > 0) & (shifted > 0)
    ratios = (closes[usable] / shifted[usable]).dropna()
    if len(ratios) < 2:
        return None
    logs = ratios.map(math.log)
    return float(logs.std(ddof=1) * math.sqrt(TRADING_DAYS))


def _fetch_yfinance(ticker: str) -> pd.DataFrame:
    history = yf.Ticker(ticker).history(period=PERIOD, auto_adjust=True, actions=False)
    if history is None or history.empty:
        raise PriceError(f"No daily prices returned for {ticker}.")
    return history


def _normalize(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if "Close" not in frame.columns:
        raise PriceError(f"Price history for {ticker} has no Close column.")
    close = frame["Close"].dropna()
    dates = pd.to_datetime(close.index)
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    prices = pd.DataFrame({"date": dates, "close": close.to_numpy(dtype="float64")})
    prices = prices.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if prices.empty:
        raise PriceError(f"No daily prices returned for {ticker}.")
    return prices


def _clean_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not symbol or _TICKER.fullmatch(symbol) is None:
        raise PriceError(f"Ticker {ticker!r} is empty or has unsupported characters.")
    return symbol


def _read_cache(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path, parse_dates=["date"])
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.warning("Ignoring unreadable price cache %s: %s", path, exc)
        return None
    if frame.empty or "close" not in frame.columns:
        return None
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def _write_cache(path: Path, prices: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    prices.to_csv(temporary, index=False)
    temporary.replace(path)
