"""Price stats and cache tests. yfinance is not called."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.data.prices import PriceError, get_price_history, price_stats


def _history() -> pd.DataFrame:
    """Closes chosen so the one-year return and drawdown are exact.

    90 / 120 - 1 = -0.25, and the deepest drop is 90 against the peak of 120.
    """
    index = pd.to_datetime(["2020-01-01", "2020-06-01", "2021-01-01", "2022-01-01"])
    return pd.DataFrame({"Close": [100.0, 80.0, 120.0, 90.0]}, index=index)


def test_price_stats_match_the_hand_calculation() -> None:
    """Return, volatility, and drawdown match the series above."""
    prices = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-06-01", "2021-01-01", "2022-01-01"]),
            "close": [100.0, 80.0, 120.0, 90.0],
        }
    )
    stats = price_stats(prices)
    returns = [math.log(80 / 100), math.log(120 / 80), math.log(90 / 120)]
    mean = sum(returns) / len(returns)
    variance = sum((item - mean) ** 2 for item in returns) / (len(returns) - 1)
    expected_volatility = math.sqrt(variance) * math.sqrt(252)

    assert stats["one_year_return"] == pytest.approx(-0.25)
    assert stats["max_drawdown"] == pytest.approx(-0.25)
    assert stats["volatility"] == pytest.approx(expected_volatility)
    assert stats["volatility"] == pytest.approx(6.078669049705212)


def test_price_history_is_cached(tmp_path: Path) -> None:
    """The second call reads the CSV and does not fetch again."""
    calls = {"count": 0}

    def fetch(ticker: str) -> pd.DataFrame:
        calls["count"] += 1
        assert ticker == "AAPL"
        return _history()

    first, stats = get_price_history("aapl", cache_dir=tmp_path, fetcher=fetch)
    second, _stats = get_price_history("AAPL", cache_dir=tmp_path, fetcher=fetch)

    assert calls["count"] == 1
    assert first["close"].tolist() == [100.0, 80.0, 120.0, 90.0]
    assert second["close"].tolist() == first["close"].tolist()
    assert stats["one_year_return"] == pytest.approx(-0.25)
    assert (tmp_path / "prices-AAPL-5y.csv").is_file()


def test_blank_ticker_is_rejected(tmp_path: Path) -> None:
    """An empty ticker fails before any download."""
    with pytest.raises(PriceError, match="empty"):
        get_price_history("  ", cache_dir=tmp_path, fetcher=_history)
