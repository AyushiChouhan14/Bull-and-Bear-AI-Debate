"""Growth, margins, free cash flow, leverage, and ROE."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import cast

import pandas as pd

logger = logging.getLogger(__name__)

REVENUE = "Revenues"
OPERATING_INCOME = "OperatingIncomeLoss"
NET_INCOME = "NetIncomeLoss"
OPERATING_CASH_FLOW = "NetCashProvidedByUsedInOperatingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
LONG_TERM_DEBT = "LongTermDebt"
EQUITY = "StockholdersEquity"
GROSS_PROFIT = "GrossProfit"
COST_METRICS = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")

MARGIN_DROP = 0.03
CAGR_YEARS = 3

CARD_IDS = (
    "revenue_growth_yoy",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "free_cash_flow",
    "fcf_margin",
    "debt_to_equity",
    "roe",
    "revenue_cagr_3y",
)

RATIO_COLUMNS = [
    "fy",
    "end",
    "revenue",
    "revenue_growth_yoy",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "free_cash_flow",
    "fcf_margin",
    "debt_to_equity",
    "roe",
    "revenue_cagr_3y",
    "margin_drop",
    "fcf_negative",
    "debt_to_equity_rising",
]

_MISSING = {
    "revenue_growth_yoy": "Revenue growth is unavailable because two consecutive fiscal years of revenue were not found.",
    "gross_margin": "Gross margin is unavailable because gross profit or cost of revenue was not in the annual facts.",
    "operating_margin": "Operating margin is unavailable because operating income or revenue was missing.",
    "net_margin": "Net margin is unavailable because net income or revenue was missing.",
    "free_cash_flow": "Free cash flow is unavailable because operating cash flow or capex was missing.",
    "fcf_margin": "Free-cash-flow margin is unavailable because free cash flow or revenue was missing.",
    "debt_to_equity": "Debt-to-equity is unavailable because long-term debt or stockholders' equity was missing.",
    "roe": "Return on equity is unavailable because net income or stockholders' equity was missing.",
    "revenue_cagr_3y": "Three-year revenue CAGR is unavailable because revenue four fiscal years apart was not found.",
}


@dataclass(frozen=True)
class MetricCard:
    """Latest value of one ratio."""

    value: float | None
    period: str
    description: str


def compute_ratios(annual: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, MetricCard]]:
    """Compute yearly ratios and latest-year metric cards from tidy annual facts.

    Margins, growth, and CAGR are decimals (0.10 means 10%). Capex is the
    cash spent, so free cash flow is operating cash flow minus capex. A margin
    drop is a decline of more than 3 percentage points from the prior fiscal
    year. Debt-to-equity is flagged when it rises for two consecutive years.
    """
    values = _values_by_metric(_require_columns(annual))
    years = sorted({year for series in values.values() for year in series})
    rows = [_year_row(year, values) for year in years]
    frame = pd.DataFrame(rows, columns=RATIO_COLUMNS)
    for column in ("margin_drop", "fcf_negative", "debt_to_equity_rising"):
        if frame.empty:
            frame[column] = pd.Series(dtype=bool)
        else:
            frame[column] = frame[column].astype(bool)
    cards = _cards(rows)
    logger.debug("Computed ratios for %s fiscal years", len(rows))
    return frame, cards


def _require_columns(annual: pd.DataFrame) -> pd.DataFrame:
    required = {"metric", "fy", "value"}
    missing = required.difference(annual.columns)
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"Annual facts are missing columns: {joined}.")
    return annual


def _values_by_metric(annual: pd.DataFrame) -> dict[str, dict[int, tuple[float, str]]]:
    """Keep one value per metric and fiscal year, preferring the latest filing."""
    work = annual.copy()
    if work.empty:
        return {}
    if "filed" in work.columns:
        work = work.sort_values("filed", kind="mergesort")
    found: dict[str, dict[int, tuple[float, str]]] = {}
    has_end = "end" in work.columns
    for record in work.to_dict(orient="records"):
        raw_value = record.get("value")
        raw_year = record.get("fy")
        if raw_value is None or raw_year is None or _missing_number(raw_value):
            continue
        year = int(raw_year)
        end = str(record.get("end") or "") if has_end else ""
        found.setdefault(str(record.get("metric")), {})[year] = (float(raw_value), end)
    return found


def _year_row(year: int, values: dict[str, dict[int, tuple[float, str]]]) -> dict[str, object]:
    revenue = _at(values, REVENUE, year)
    prior_revenue = _at(values, REVENUE, year - 1)
    revenue_3y = _at(values, REVENUE, year - CAGR_YEARS)
    operating_income = _at(values, OPERATING_INCOME, year)
    net_income = _at(values, NET_INCOME, year)
    cash_flow = _at(values, OPERATING_CASH_FLOW, year)
    capex = _at(values, CAPEX, year)
    debt = _at(values, LONG_TERM_DEBT, year)
    equity = _at(values, EQUITY, year)

    gross = _gross_margin(values, year, revenue)
    operating = _margin(operating_income, revenue)
    net = _margin(net_income, revenue)
    free_cash_flow = None if cash_flow is None or capex is None else cash_flow - capex
    growth = _growth(revenue, prior_revenue)
    prior_gross = _gross_margin(values, year - 1, _at(values, REVENUE, year - 1))
    prior_operating = _margin(_at(values, OPERATING_INCOME, year - 1), prior_revenue)
    prior_net = _margin(_at(values, NET_INCOME, year - 1), prior_revenue)

    return {
        "fy": year,
        "end": _end(values, year),
        "revenue": _nan(revenue),
        "revenue_growth_yoy": _nan(growth),
        "gross_margin": _nan(gross),
        "operating_margin": _nan(operating),
        "net_margin": _nan(net),
        "free_cash_flow": _nan(free_cash_flow),
        "fcf_margin": _nan(_margin(free_cash_flow, revenue)),
        "debt_to_equity": _nan(_over_equity(debt, equity)),
        "roe": _nan(_over_equity(net_income, equity)),
        "revenue_cagr_3y": _nan(_cagr(revenue, revenue_3y)),
        "margin_drop": _dropped(gross, prior_gross) or _dropped(operating, prior_operating) or _dropped(net, prior_net),
        "fcf_negative": free_cash_flow is not None and free_cash_flow < 0,
        "debt_to_equity_rising": _debt_rising(values, year),
    }


def _cards(rows: list[dict[str, object]]) -> dict[str, MetricCard]:
    cards: dict[str, MetricCard] = {}
    for card_id in CARD_IDS:
        chosen = _latest(rows, card_id)
        if chosen is None:
            cards[card_id] = MetricCard(None, "", _MISSING[card_id])
            continue
        year = int(cast(int | float | str, chosen["fy"]))
        value = float(cast(int | float | str, chosen[card_id]))
        cards[card_id] = MetricCard(value, f"FY{year}", _describe(card_id, value, year))
    return cards


def _describe(card_id: str, value: float, year: int) -> str:
    period = f"FY{year}"
    if card_id == "revenue_growth_yoy":
        return _growth_sentence("Revenue", value, year - 1, year)
    if card_id == "revenue_cagr_3y":
        return f"Revenue compounded at {value * 100:.1f}% a year from FY{year - CAGR_YEARS} to {period}."
    if card_id == "gross_margin":
        return f"Gross margin was {value * 100:.1f}% in {period}."
    if card_id == "operating_margin":
        return f"Operating margin was {value * 100:.1f}% in {period}."
    if card_id == "net_margin":
        return f"Net margin was {value * 100:.1f}% in {period}."
    if card_id == "free_cash_flow":
        return f"Free cash flow was {_dollars(value)} in {period}."
    if card_id == "fcf_margin":
        return f"Free cash flow was {value * 100:.1f}% of revenue in {period}."
    if card_id == "debt_to_equity":
        return f"Long-term debt was {value:.2f} times stockholders' equity in {period}."
    if card_id == "roe":
        return f"Return on equity was {value * 100:.1f}% in {period}."
    raise KeyError(card_id)


def _growth_sentence(noun: str, value: float, start: int, end: int) -> str:
    if math.isclose(value, 0.0, abs_tol=1e-12):
        return f"{noun} was unchanged from FY{start} to FY{end}."
    verb = "grew" if value > 0 else "fell"
    return f"{noun} {verb} {abs(value) * 100:.1f}% from FY{start} to FY{end}."


def _dollars(value: float) -> str:
    sign = "-" if value < 0 else ""
    amount = abs(value)
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:.1f} billion"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:.1f} million"
    if float(amount).is_integer():
        return f"{sign}${amount:,.0f}"
    return f"{sign}${amount:,.2f}"


def _latest(rows: list[dict[str, object]], column: str) -> dict[str, object] | None:
    for row in reversed(rows):
        if not _missing_number(row.get(column)):
            return row
    return None


def _gross_margin(
    values: dict[str, dict[int, tuple[float, str]]],
    year: int,
    revenue: float | None,
) -> float | None:
    gross_profit = _at(values, GROSS_PROFIT, year)
    if gross_profit is not None:
        return _margin(gross_profit, revenue)
    for metric in COST_METRICS:
        cost = _at(values, metric, year)
        if cost is not None and revenue is not None and revenue > 0:
            return (revenue - cost) / revenue
    return None


def _debt_rising(values: dict[str, dict[int, tuple[float, str]]], year: int) -> bool:
    ratios = [
        _over_equity(_at(values, LONG_TERM_DEBT, year - offset), _at(values, EQUITY, year - offset))
        for offset in (2, 1, 0)
    ]
    first, second, third = ratios
    if first is None or second is None or third is None:
        return False
    return third > second > first


def _end(values: dict[str, dict[int, tuple[float, str]]], year: int) -> str:
    for metric in (REVENUE, OPERATING_INCOME, NET_INCOME, EQUITY):
        point = values.get(metric, {}).get(year)
        if point is not None and point[1]:
            return point[1]
    return ""


def _at(values: dict[str, dict[int, tuple[float, str]]], metric: str, year: int) -> float | None:
    point = values.get(metric, {}).get(year)
    if point is None:
        return None
    return point[0]


def _margin(numerator: float | None, revenue: float | None) -> float | None:
    if numerator is None or revenue is None or revenue <= 0:
        return None
    return numerator / revenue


def _over_equity(numerator: float | None, equity: float | None) -> float | None:
    if numerator is None or equity is None or equity == 0:
        return None
    return numerator / equity


def _growth(current: float | None, prior: float | None) -> float | None:
    if current is None or prior is None or prior <= 0:
        return None
    return current / prior - 1


def _cagr(current: float | None, prior: float | None) -> float | None:
    if current is None or prior is None or prior <= 0 or current <= 0:
        return None
    return (current / prior) ** (1 / CAGR_YEARS) - 1


def _dropped(current: float | None, prior: float | None) -> bool:
    if current is None or prior is None:
        return False
    return current - prior < -MARGIN_DROP


def _missing_number(value: object) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True


def _nan(value: float | None) -> float:
    if value is None:
        return math.nan
    return value
