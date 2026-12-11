"""Tests for the SEC client. Network calls are mocked."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
import requests

from src.config import ConfigError, load_settings
from src.data.sec_client import (
    ANNUAL_COLUMNS,
    FILING_COLUMNS,
    EdgarClient,
    SecError,
    extract_annual_facts,
    main,
)

TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["8-K", "10-Q", "10-K", "4", "10-Q", "10-K", "10-Q"],
            "filingDate": [
                "2024-12-01",
                "2024-08-01",
                "2024-11-01",
                "2024-07-01",
                "2024-05-01",
                "2023-11-01",
                "2024-02-01",
            ],
            "accessionNumber": [
                "0000320193-24-000099",
                "0000320193-24-000080",
                "0000320193-24-000123",
                "0000320193-24-000070",
                "0000320193-24-000050",
                "0000320193-23-000106",
                "0000320193-24-000010",
            ],
            "primaryDocument": [
                "eight.htm",
                "q3.htm",
                "a10k.htm",
                "form4.xml",
                "q2.htm",
                "a10k-prev.htm",
                "q1.htm",
            ],
        }
    }
}


class FakeResponse:
    """Minimal response object the client reads."""

    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


def _client(tmp_path: Path, session: object) -> EdgarClient:
    return EdgarClient(
        "Bull vs Bear tests tests@example.com",
        tmp_path,
        max_rps=1000,
        session=session,  # type: ignore[arg-type]
    )


def _fact(
    year: int,
    value: float,
    filed: str,
    *,
    form: str = "10-K",
    fp: str = "FY",
    accn: str | None = None,
) -> dict[str, object]:
    return {
        "end": f"{year}-09-28",
        "val": value,
        "accn": accn or f"0000320193-{year % 100:02d}-000001",
        "fy": year,
        "fp": fp,
        "form": form,
        "filed": filed,
    }


def test_ticker_to_cik_sends_user_agent_and_pads_cik(tmp_path: Path) -> None:
    """A ticker lookup uses the configured User-Agent and returns a 10-digit CIK."""
    session = requests.Session()
    session.get = lambda *args, **kwargs: FakeResponse(200, json.dumps(TICKERS))  # type: ignore[method-assign]
    client = _client(tmp_path, session)

    assert client.ticker_to_cik("aapl") == "0000320193"
    captured: dict[str, object] = {}

    def capture(url: str, headers: dict[str, str], timeout: int) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse(200, json.dumps(TICKERS))

    session.get = capture  # type: ignore[method-assign]
    client.cache_dir.joinpath(next(client.cache_dir.iterdir()).name).unlink()
    assert client.ticker_to_cik("msft") == "0000789019"
    assert captured["url"] == "https://www.sec.gov/files/company_tickers.json"
    assert captured["headers"]["User-Agent"] == "Bull vs Bear tests tests@example.com"  # type: ignore[index]


def test_unknown_ticker_raises(tmp_path: Path) -> None:
    """A ticker missing from the SEC file raises a clear error."""
    session = requests.Session()
    session.get = lambda *args, **kwargs: FakeResponse(200, json.dumps(TICKERS))  # type: ignore[method-assign]
    client = _client(tmp_path, session)

    with pytest.raises(SecError, match="No CIK found for ticker ZZ"):
        client.ticker_to_cik("zz")


def test_get_filings_filters_sorts_and_builds_urls(tmp_path: Path) -> None:
    """Filings keep the newest 10-K and 10-Q rows and point at the archives URL."""
    session = requests.Session()
    session.get = lambda *args, **kwargs: FakeResponse(200, json.dumps(SUBMISSIONS))  # type: ignore[method-assign]
    client = _client(tmp_path, session)

    frame = client.get_filings("320193", n=4)

    assert list(frame.columns) == FILING_COLUMNS
    assert frame["form"].tolist() == ["10-K", "10-Q", "10-Q", "10-Q"]
    assert frame.iloc[0]["filingDate"] == "2024-11-01"
    assert frame.iloc[0]["url"] == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/a10k.htm"
    )
    assert "2023-11-01" not in set(frame["filingDate"])


def test_download_uses_cache_and_retries_transient_status(tmp_path: Path) -> None:
    """A 503 is retried, and a second download of the same URL does not hit the network."""
    calls = {"count": 0}

    def get(url: str, headers: dict[str, str], timeout: int) -> FakeResponse:
        calls["count"] += 1
        if calls["count"] == 1:
            return FakeResponse(503, "busy")
        return FakeResponse(200, "<html>filing</html>")

    session = requests.Session()
    session.get = get  # type: ignore[method-assign]
    client = _client(tmp_path, session)
    url = "https://www.sec.gov/Archives/edgar/data/320193/example.htm"

    assert client.download_filing_html(url) == "<html>filing</html>"
    assert client.download_filing_html(url) == "<html>filing</html>"
    assert calls["count"] == 2


def test_not_found_is_not_retried_or_cached(tmp_path: Path) -> None:
    """A 404 fails once and leaves the cache empty."""
    calls = {"count": 0}

    def get(url: str, headers: dict[str, str], timeout: int) -> FakeResponse:
        calls["count"] += 1
        return FakeResponse(404, "missing")

    session = requests.Session()
    session.get = get  # type: ignore[method-assign]
    client = _client(tmp_path, session)

    with pytest.raises(SecError, match="404"):
        client.download_filing_html("https://www.sec.gov/missing.htm")
    assert calls["count"] == 1
    assert list(tmp_path.iterdir()) == []


def test_extract_annual_facts_falls_back_and_keeps_latest_filing() -> None:
    """Annual rows drop quarters, prefer the primary tag, and keep the latest filing."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            _fact(2023, 100, "2023-11-01", accn="0000320193-23-000001"),
                            _fact(2023, 110, "2024-11-01", accn="0000320193-24-000123"),
                            _fact(2024, 200, "2024-11-01", accn="0000320193-24-000123"),
                            _fact(2024, 50, "2024-08-01", form="10-Q", fp="Q3"),
                        ]
                    }
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            _fact(2022, 90, "2023-11-01"),
                            _fact(2024, 999, "2024-11-01"),
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            _fact(2024, 70, "2024-11-01", accn="0000320193-24-000123"),
                            _fact(
                                2024,
                                80,
                                "2024-12-15",
                                form="10-K/A",
                                accn="0000320193-24-000200",
                            ),
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {"USD": [_fact(2024, 15, "2024-08-01", form="10-Q", fp="Q3")]}
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-09-28",
                                "val": 300,
                                "accn": "0000320193-24-000123",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2024-11-01",
                            }
                        ]
                    }
                },
            }
        }
    }

    frame = extract_annual_facts(facts)
    revenue = frame[frame["metric"] == "Revenues"].set_index("fy")
    income = frame[frame["metric"] == "NetIncomeLoss"].iloc[0]

    assert list(frame.columns) == ANNUAL_COLUMNS
    assert revenue.loc[2022, "tag"] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert revenue.loc[2022, "value"] == 90
    assert revenue.loc[2023, "value"] == 110
    assert revenue.loc[2024, "tag"] == "Revenues"
    assert revenue.loc[2024, "value"] == 200
    assert income["value"] == 80
    assert income["form"] == "10-K/A"
    assert frame[frame["metric"] == "Assets"].iloc[0]["value"] == 300
    assert "OperatingIncomeLoss" not in set(frame["metric"])


def test_comparative_columns_follow_period_end_not_filing_year() -> None:
    """Prior-year columns inside a 10-K keep their own year, and quarters drop out."""
    def row(
        start: str,
        end: str,
        value: float,
        fy: int,
        filed: str,
        accn: str,
    ) -> dict[str, object]:
        return {
            "start": start,
            "end": end,
            "val": value,
            "fy": fy,
            "fp": "FY",
            "form": "10-K",
            "filed": filed,
            "accn": accn,
        }

    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            row("2022-10-01", "2023-09-30", 10, 2023, "2023-11-01", "0000000001-23-000001"),
                            row("2022-10-01", "2023-09-30", 11, 2024, "2024-11-01", "0000000001-24-000001"),
                            row("2023-10-01", "2024-09-28", 20, 2024, "2024-11-01", "0000000001-24-000001"),
                            row("2023-10-01", "2024-09-28", 21, 2025, "2025-11-01", "0000000001-25-000001"),
                            row("2024-09-29", "2025-09-27", 30, 2025, "2025-11-01", "0000000001-25-000001"),
                            row("2024-09-29", "2024-12-28", 9, 2025, "2025-11-01", "0000000001-25-000001"),
                        ]
                    }
                }
            }
        }
    }

    frame = extract_annual_facts(facts).set_index("fy")

    assert frame.loc[2023, "value"] == 11
    assert frame.loc[2023, "end"] == "2023-09-30"
    assert frame.loc[2024, "value"] == 21
    assert frame.loc[2025, "value"] == 30
    assert set(frame["value"]) == {11, 21, 30}


def test_load_settings_requires_user_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing SEC_USER_AGENT fails before any SEC request is made."""
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(ConfigError, match="SEC_USER_AGENT"):
        load_settings(tmp_path / "missing.env")

    monkeypatch.setenv("SEC_USER_AGENT", "Example example@example.com")
    settings = load_settings(tmp_path / "missing.env")
    assert settings.sec_user_agent == "Example example@example.com"
    assert settings.sec_max_rps == 10


def test_cli_logs_lookup_without_network(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The CLI reports a ticker from injected data and does not open the network."""
    filings = pd.DataFrame(
        [
            {
                "form": "10-K",
                "filingDate": "2024-11-01",
                "accessionNumber": "0000320193-24-000123",
                "primaryDocument": "a10k.htm",
                "url": "https://www.sec.gov/example.htm",
            }
        ]
    )
    monkeypatch.setattr("src.data.sec_client.ticker_to_cik", lambda ticker, client=None: "0000320193")
    monkeypatch.setattr("src.data.sec_client.get_filings", lambda cik, client=None: filings)
    monkeypatch.setattr("src.data.sec_client.get_company_facts", lambda cik, client=None: {"facts": {}})
    monkeypatch.setattr(
        "src.data.sec_client.download_filing_html",
        lambda url, client=None: "<html>ok</html>",
    )

    with caplog.at_level(logging.INFO):
        code = main(["AAPL"])

    assert code == 0
    assert "0000320193" in caplog.text
    assert "10-K" in caplog.text
    assert "9 chars" in caplog.text or "8 chars" in caplog.text or "Downloaded 10-K" in caplog.text
