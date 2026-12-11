"""Hand-calculated ratio tests."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.analytics.ratios import CARD_IDS, compute_ratios


def _facts(rows: list[tuple[str, int, float, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": metric, "fy": year, "value": value, "end": end, "filed": end}
            for metric, year, value, end in rows
        ]
    )


def _sample() -> pd.DataFrame:
    """Four fiscal years with round inputs.

    FY2024 revenue CAGR uses 180 / 100 over three years.
    FY2023 free cash flow is 10 - 20 = -10.
    Debt-to-equity rises from 0.50 to 0.60 to 1.25.
    Operating margin falls from 40% to 20% to 10%, then recovers to 20%.
    """
    rows: list[tuple[str, int, float, str]] = []
    yearly = {
        2021: ("2021-12-31", 100, 40, 20, 50, 10, 20, 40, None),
        2022: ("2022-12-31", 150, 30, 15, 40, 15, 30, 50, None),
        2023: ("2023-12-31", 120, 12, 6, 10, 20, 50, 40, None),
        2024: ("2024-12-31", 180, 36, 18, 30, 5, 40, 60, 90),
    }
    for year, (end, revenue, operating, net, cash, capex, debt, equity, gross) in yearly.items():
        rows.extend(
            [
                ("Revenues", year, revenue, end),
                ("OperatingIncomeLoss", year, operating, end),
                ("NetIncomeLoss", year, net, end),
                ("NetCashProvidedByUsedInOperatingActivities", year, cash, end),
                ("PaymentsToAcquirePropertyPlantAndEquipment", year, capex, end),
                ("LongTermDebt", year, debt, end),
                ("StockholdersEquity", year, equity, end),
            ]
        )
        if gross is not None:
            rows.append(("GrossProfit", year, gross, end))
    return _facts(rows)


def test_hand_calculated_ratios_and_cards() -> None:
    """The sample years match ratios computed by hand."""
    frame, cards = compute_ratios(_sample())
    by_year = frame.set_index("fy")

    assert by_year.loc[2022, "revenue_growth_yoy"] == pytest.approx(0.5)
    assert by_year.loc[2023, "revenue_growth_yoy"] == pytest.approx(-0.2)
    assert by_year.loc[2024, "revenue_growth_yoy"] == pytest.approx(0.5)
    assert math.isnan(by_year.loc[2021, "revenue_growth_yoy"])
    assert by_year.loc[2024, "revenue_cagr_3y"] == pytest.approx((180 / 100) ** (1 / 3) - 1)
    assert math.isnan(by_year.loc[2023, "revenue_cagr_3y"])

    assert by_year.loc[2021, "operating_margin"] == pytest.approx(0.40)
    assert by_year.loc[2022, "operating_margin"] == pytest.approx(0.20)
    assert by_year.loc[2023, "operating_margin"] == pytest.approx(0.10)
    assert by_year.loc[2024, "operating_margin"] == pytest.approx(0.20)
    assert by_year.loc[2024, "net_margin"] == pytest.approx(0.10)
    assert by_year.loc[2024, "gross_margin"] == pytest.approx(0.50)
    assert math.isnan(by_year.loc[2023, "gross_margin"])

    assert by_year.loc[2021, "free_cash_flow"] == pytest.approx(40)
    assert by_year.loc[2022, "free_cash_flow"] == pytest.approx(25)
    assert by_year.loc[2023, "free_cash_flow"] == pytest.approx(-10)
    assert by_year.loc[2024, "free_cash_flow"] == pytest.approx(25)
    assert by_year.loc[2024, "fcf_margin"] == pytest.approx(25 / 180)

    assert by_year.loc[2021, "debt_to_equity"] == pytest.approx(0.50)
    assert by_year.loc[2022, "debt_to_equity"] == pytest.approx(0.60)
    assert by_year.loc[2023, "debt_to_equity"] == pytest.approx(1.25)
    assert by_year.loc[2024, "debt_to_equity"] == pytest.approx(40 / 60)
    assert by_year.loc[2024, "roe"] == pytest.approx(0.30)

    assert by_year["margin_drop"].tolist() == [False, True, True, False]
    assert by_year["fcf_negative"].tolist() == [False, False, True, False]
    assert by_year["debt_to_equity_rising"].tolist() == [False, False, True, False]

    assert set(cards) == set(CARD_IDS)
    assert cards["revenue_growth_yoy"].value == pytest.approx(0.5)
    assert cards["revenue_growth_yoy"].period == "FY2024"
    assert cards["revenue_growth_yoy"].description == "Revenue grew 50.0% from FY2023 to FY2024."
    assert cards["gross_margin"].description == "Gross margin was 50.0% in FY2024."
    assert cards["operating_margin"].description == "Operating margin was 20.0% in FY2024."
    assert cards["net_margin"].description == "Net margin was 10.0% in FY2024."
    assert cards["free_cash_flow"].value == pytest.approx(25)
    assert cards["free_cash_flow"].description == "Free cash flow was $25 in FY2024."
    assert cards["fcf_margin"].description == "Free cash flow was 13.9% of revenue in FY2024."
    assert cards["debt_to_equity"].description == (
        "Long-term debt was 0.67 times stockholders' equity in FY2024."
    )
    assert cards["roe"].description == "Return on equity was 30.0% in FY2024."
    assert cards["revenue_cagr_3y"].description == (
        "Revenue compounded at 21.6% a year from FY2021 to FY2024."
    )


def test_gap_year_does_not_count_as_one_year_of_growth() -> None:
    """A missing fiscal year is not treated as the prior year."""
    frame, _cards = compute_ratios(
        _facts(
            [
                ("Revenues", 2020, 100, "2020-12-31"),
                ("Revenues", 2022, 200, "2022-12-31"),
            ]
        )
    )
    assert math.isnan(frame.loc[frame["fy"] == 2022, "revenue_growth_yoy"].iloc[0])


def test_margin_drop_is_strictly_more_than_three_points() -> None:
    """A decline of exactly 3 points is not flagged."""
    exact, _cards = compute_ratios(
        _facts(
            [
                ("Revenues", 2023, 100, "2023-12-31"),
                ("OperatingIncomeLoss", 2023, 20, "2023-12-31"),
                ("Revenues", 2024, 100, "2024-12-31"),
                ("OperatingIncomeLoss", 2024, 17, "2024-12-31"),
            ]
        )
    )
    larger, _cards = compute_ratios(
        _facts(
            [
                ("Revenues", 2023, 100, "2023-12-31"),
                ("OperatingIncomeLoss", 2023, 20, "2023-12-31"),
                ("Revenues", 2024, 100, "2024-12-31"),
                ("OperatingIncomeLoss", 2024, 16.9, "2024-12-31"),
            ]
        )
    )
    assert bool(exact.loc[exact["fy"] == 2024, "margin_drop"].iloc[0]) is False
    assert bool(larger.loc[larger["fy"] == 2024, "margin_drop"].iloc[0]) is True


def test_gross_margin_from_cost_of_revenue() -> None:
    """Cost of revenue is used when gross profit is absent."""
    frame, cards = compute_ratios(
        _facts(
            [
                ("Revenues", 2024, 100, "2024-12-31"),
                ("CostOfRevenue", 2024, 40, "2024-12-31"),
            ]
        )
    )
    assert frame.iloc[0]["gross_margin"] == pytest.approx(0.60)
    assert cards["gross_margin"].description == "Gross margin was 60.0% in FY2024."


def test_zero_equity_leaves_leverage_empty() -> None:
    """Dividing by zero equity does not produce a ratio."""
    frame, cards = compute_ratios(
        _facts(
            [
                ("NetIncomeLoss", 2024, 10, "2024-12-31"),
                ("LongTermDebt", 2024, 5, "2024-12-31"),
                ("StockholdersEquity", 2024, 0, "2024-12-31"),
            ]
        )
    )
    assert math.isnan(frame.iloc[0]["roe"])
    assert math.isnan(frame.iloc[0]["debt_to_equity"])
    assert cards["roe"].value is None
