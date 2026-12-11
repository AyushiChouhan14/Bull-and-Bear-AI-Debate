"""SEC EDGAR client with rate limiting, disk cache, and retries."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import ConfigError, load_settings

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

FILING_COLUMNS = ["form", "filingDate", "accessionNumber", "primaryDocument", "url"]
ANNUAL_COLUMNS = ["metric", "tag", "fy", "end", "filed", "value", "unit", "accn", "form", "fp"]
ANNUAL_FORMS = {"10-K", "10-K/A"}
MIN_ANNUAL_DAYS = 300
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
_TIMEOUT_SECONDS = 30

# Primary tag first. Later names are used only for a year the earlier tag does not cover.
DEFAULT_TAGS: dict[str, tuple[str, ...]] = {
    "Revenues": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ),
    "NetIncomeLoss": ("NetIncomeLoss", "ProfitLoss"),
    "OperatingIncomeLoss": ("OperatingIncomeLoss",),
    "NetCashProvidedByUsedInOperatingActivities": (
        "NetCashProvidedByUsedInOperatingActivities",
    ),
    "PaymentsToAcquirePropertyPlantAndEquipment": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
    ),
    "LongTermDebt": ("LongTermDebt", "LongTermDebtNoncurrent"),
    "StockholdersEquity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "Assets": ("Assets",),
    "Liabilities": ("Liabilities",),
}


class SecError(RuntimeError):
    """Raised when an SEC lookup or request fails."""


def _is_retryable(exc: BaseException) -> bool:
    """Return True for timeouts, connection errors, and transient HTTP statuses."""
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in RETRY_STATUS_CODES
    return False


def cik10(cik: str | int) -> str:
    """Return a CIK zero-padded to 10 digits."""
    try:
        number = int(str(cik).strip())
    except (TypeError, ValueError) as exc:
        raise SecError(f"CIK must be numeric, got {cik!r}.") from exc
    if number < 0:
        raise SecError(f"CIK must be positive, got {cik!r}.")
    return f"{number:010d}"


def filing_document_url(cik: str | int, accession: str, primary_document: str) -> str:
    """Build the EDGAR archives URL for one filing document."""
    accession_key = accession.replace("-", "")
    return ARCHIVES_URL.format(
        cik=str(int(cik10(cik))),
        accession=accession_key,
        document=primary_document,
    )


class EdgarClient:
    """HTTP client for the SEC endpoints this project uses."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        *,
        max_rps: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        """Store the caller identity, cache directory, and request pace."""
        cleaned = user_agent.strip()
        if not cleaned:
            raise SecError("SEC User-Agent is empty.")
        if max_rps <= 0:
            raise SecError("max_rps must be positive.")
        self.user_agent = cleaned
        self.cache_dir = cache_dir
        self._min_interval = 1.0 / max_rps
        self._session = session or requests.Session()
        self._lock = threading.Lock()
        self._last_request = 0.0

    def headers(self) -> dict[str, str]:
        """Headers sent on every SEC request."""
        return {
            "User-Agent": self.user_agent,
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            "Accept-Encoding": "gzip, deflate",
        }

    def ticker_to_cik(self, ticker: str) -> str:
        """Return the 10-digit CIK for a ticker, using the cached ticker file."""
        wanted = ticker.strip().upper()
        if not wanted:
            raise SecError("Ticker is empty.")
        payload = self.get_json(TICKERS_URL)
        for entry in _ticker_entries(payload):
            if str(entry.get("ticker", "")).upper() != wanted:
                continue
            try:
                return cik10(entry["cik_str"])
            except (KeyError, SecError) as exc:
                raise SecError(f"Ticker {wanted} has no numeric CIK.") from exc
        raise SecError(f"No CIK found for ticker {wanted}.")

    def get_filings(
        self,
        cik: str | int,
        form_types: tuple[str, ...] = ("10-K", "10-Q"),
        n: int = 4,
    ) -> pd.DataFrame:
        """Return the newest matching filings from the submissions API."""
        if n < 0:
            raise SecError("n must be zero or greater.")
        padded = cik10(cik)
        payload = self.get_json(SUBMISSIONS_URL.format(cik=padded))
        recent = (payload.get("filings") or {}).get("recent") or {}
        forms = list(recent.get("form") or [])
        dates = list(recent.get("filingDate") or [])
        accessions = list(recent.get("accessionNumber") or [])
        documents = list(recent.get("primaryDocument") or [])
        lengths = {len(forms), len(dates), len(accessions), len(documents)}
        if len(lengths) != 1:
            raise SecError("SEC submissions payload has uneven filing arrays.")
        wanted = {form.upper() for form in form_types}
        rows: list[dict[str, str]] = []
        for form, filed, accession, document in zip(forms, dates, accessions, documents):
            if str(form).upper() not in wanted or not document:
                continue
            rows.append(
                {
                    "form": str(form),
                    "filingDate": str(filed),
                    "accessionNumber": str(accession),
                    "primaryDocument": str(document),
                    "url": filing_document_url(padded, str(accession), str(document)),
                }
            )
        rows.sort(key=lambda row: row["filingDate"], reverse=True)
        return pd.DataFrame(rows[:n], columns=FILING_COLUMNS)

    def download_filing_html(self, url: str) -> str:
        """Download filing HTML, reading the disk cache when the URL was fetched before."""
        return self._get_text(url)

    def get_company_facts(self, cik: str | int) -> dict[str, Any]:
        """Return the companyfacts JSON document for a CIK."""
        payload = self.get_json(COMPANYFACTS_URL.format(cik=cik10(cik)))
        if not isinstance(payload, dict):
            raise SecError("SEC companyfacts payload was not a JSON object.")
        return payload

    def get_json(self, url: str) -> Any:
        """Fetch a JSON document, using the disk cache and retrying transient failures."""
        try:
            return json.loads(self._get_text(url))
        except json.JSONDecodeError as exc:
            raise SecError(f"SEC returned invalid JSON for {url}.") from exc

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.cache"

    def _read_cache(self, url: str) -> str | None:
        path = self._cache_path(url)
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def _write_cache(self, url: str, text: str) -> None:
        path = self._cache_path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    def _pace(self) -> None:
        """Sleep so uncached requests stay at or below max_rps."""
        with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _fetch(self, url: str) -> requests.Response:
        self._pace()
        logger.info("Fetching %s", url)
        try:
            response = self._session.get(url, headers=self.headers(), timeout=_TIMEOUT_SECONDS)
        except requests.RequestException:
            logger.warning("SEC request error for %s", url)
            raise
        if response.status_code in RETRY_STATUS_CODES:
            raise requests.HTTPError(
                f"SEC HTTP {response.status_code} for {url}",
                response=response,
            )
        return response

    def _get_text(self, url: str) -> str:
        cached = self._read_cache(url)
        if cached is not None:
            logger.debug("Cache hit %s", url)
            return cached
        try:
            response = self._fetch(url)
        except requests.RequestException as exc:
            raise SecError(f"SEC request failed for {url}.") from exc
        if response.status_code >= 400:
            raise SecError(f"SEC request failed ({response.status_code}) for {url}.")
        text = response.text
        self._write_cache(url, text)
        return text


_client: EdgarClient | None = None
_client_lock = threading.Lock()


def get_client() -> EdgarClient:
    """Return the process-wide client configured from the environment."""
    global _client
    with _client_lock:
        if _client is None:
            settings = load_settings()
            _client = EdgarClient(
                settings.sec_user_agent,
                settings.cache_dir,
                max_rps=settings.sec_max_rps,
            )
        return _client


def reset_client() -> None:
    """Drop the cached client. Tests use this so settings are read again."""
    global _client
    with _client_lock:
        _client = None


def ticker_to_cik(ticker: str, *, client: EdgarClient | None = None) -> str:
    """Return the 10-digit CIK for a ticker symbol."""
    return (client or get_client()).ticker_to_cik(ticker)


def get_filings(
    cik: str | int,
    form_types: tuple[str, ...] = ("10-K", "10-Q"),
    n: int = 4,
    *,
    client: EdgarClient | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of the newest 10-K and 10-Q filings."""
    return (client or get_client()).get_filings(cik, form_types=form_types, n=n)


def download_filing_html(url: str, *, client: EdgarClient | None = None) -> str:
    """Download one filing document, using the disk cache when present."""
    return (client or get_client()).download_filing_html(url)


def get_company_facts(cik: str | int, *, client: EdgarClient | None = None) -> dict[str, Any]:
    """Return the XBRL companyfacts JSON for a CIK."""
    return (client or get_client()).get_company_facts(cik)


def _ticker_entries(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        values = list(payload.values())
        if values and all(isinstance(item, dict) and "ticker" in item for item in values):
            return values
        if "ticker" in payload:
            return [payload]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    raise SecError("Unexpected company_tickers.json shape.")


def _is_annual_fact(row: Mapping[str, Any]) -> bool:
    """Keep full-year 10-K facts, including a later 10-K/A restatement.

    A 10-K also repeats quarterly columns with fp FY. Those spans are about
    90 days, so a duration fact is kept only when it covers at least 300 days.
    Instant facts, such as assets, have no start date and are kept.
    """
    if row.get("val") is None or row.get("fy") is None or not row.get("end"):
        return False
    if str(row.get("form", "")) not in ANNUAL_FORMS or str(row.get("fp", "")) != "FY":
        return False
    start = row.get("start")
    if not start:
        return True
    try:
        span = date.fromisoformat(str(row["end"])) - date.fromisoformat(str(start))
    except ValueError:
        return False
    return span.days >= MIN_ANNUAL_DAYS


def _latest_annual_by_year(concept: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Map each fiscal year to the latest filed annual USD fact for one tag.

    Companyfacts repeats prior periods inside a newer 10-K and labels every
    column with that filing's fy. The period end is the stable key. The fiscal
    year is the smallest fy on that end, which is the year it was first reported.
    """
    units = concept.get("units") or {}
    if not isinstance(units, Mapping):
        return {}
    series = units.get("USD")
    if not isinstance(series, list):
        return {}
    by_end: dict[str, list[dict[str, Any]]] = {}
    for row in series:
        if not isinstance(row, dict) or not _is_annual_fact(row):
            continue
        by_end.setdefault(str(row["end"]), []).append(row)
    chosen: dict[int, dict[str, Any]] = {}
    for rows in by_end.values():
        fiscal_year = min(int(row["fy"]) for row in rows)
        latest = rows[0]
        for row in rows[1:]:
            if _filed_later(row, latest):
                latest = row
        candidate = {**latest, "fy": fiscal_year}
        current = chosen.get(fiscal_year)
        if current is None or _prefer_period(candidate, current):
            chosen[fiscal_year] = candidate
    return chosen


def _prefer_period(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Choose the later period end when two ends share one fiscal year."""
    if str(candidate.get("end", "")) != str(current.get("end", "")):
        return str(candidate.get("end", "")) > str(current.get("end", ""))
    return _filed_later(candidate, current)


def _filed_later(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Return True when candidate was filed after current, or later that same day."""
    candidate_filed = str(candidate.get("filed", ""))
    current_filed = str(current.get("filed", ""))
    if candidate_filed != current_filed:
        return candidate_filed > current_filed
    return str(candidate.get("accn", "")) > str(current.get("accn", ""))


def extract_annual_facts(
    facts: Mapping[str, Any],
    tags: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Build a tidy annual DataFrame from a companyfacts document.

    Each metric tries its tags in order. A later tag fills a fiscal year only
    when the earlier tags have no full-year 10-K value. The same period reported
    again in a later filing keeps that latest filed value.
    """
    selected = DEFAULT_TAGS if tags is None else tags
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    if not isinstance(gaap, Mapping):
        gaap = {}
    records: list[dict[str, Any]] = []
    for metric, chain in selected.items():
        by_tag = {
            tag: _latest_annual_by_year(gaap[tag])
            for tag in chain
            if isinstance(gaap.get(tag), Mapping)
        }
        years: set[int] = set()
        for yearly in by_tag.values():
            years.update(yearly)
        for year in sorted(years):
            for tag in chain:
                row = by_tag.get(tag, {}).get(year)
                if row is None:
                    continue
                if tag != chain[0]:
                    logger.debug("Using fallback tag %s for %s fy %s", tag, metric, year)
                records.append(
                    {
                        "metric": metric,
                        "tag": tag,
                        "fy": year,
                        "end": str(row.get("end", "")),
                        "filed": str(row.get("filed", "")),
                        "value": float(row["val"]),
                        "unit": "USD",
                        "accn": str(row.get("accn", "")),
                        "form": str(row.get("form", "")),
                        "fp": str(row.get("fp", "")),
                    }
                )
                break
    return pd.DataFrame(records, columns=ANNUAL_COLUMNS)


def main(argv: list[str] | None = None) -> int:
    """Look up one ticker and log its CIK, recent filings, and latest annual facts."""
    from src.logging_config import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(prog="python -m src.data.sec_client")
    parser.add_argument("ticker", help="Stock ticker, for example AAPL")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        cik = ticker_to_cik(args.ticker)
        filings = get_filings(cik)
        facts = get_company_facts(cik)
        annual = extract_annual_facts(facts)
        downloaded = ""
        if not filings.empty:
            html = download_filing_html(str(filings.iloc[0]["url"]))
            downloaded = f"Downloaded {filings.iloc[0]['form']} ({len(html)} chars)."
    except (SecError, ConfigError) as exc:
        logger.error("%s", exc)
        return 1
    logger.info("%s CIK %s", args.ticker.strip().upper(), cik)
    if filings.empty:
        logger.info("Recent filings: none")
    else:
        logger.info("Recent filings:\n%s", filings.to_string(index=False))
    if annual.empty:
        logger.info("No annual facts matched the default tags.")
    else:
        latest = annual.sort_values("fy").groupby("metric", sort=False).tail(1)
        logger.info(
            "Latest annual facts:\n%s",
            latest[["metric", "tag", "fy", "value"]].to_string(index=False),
        )
    if downloaded:
        logger.info("%s", downloaded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
