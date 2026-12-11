"""Plotly figures for the dashboard, verdict, and filing pages."""

from __future__ import annotations

from typing import cast

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.agents.judge import JudgeOutcome
from src.agents.schemas import JudgeScore, Side

BULL_COLOR = "#1f8a4c"
BEAR_COLOR = "#c0392b"
_RADAR = (
    ("evidence_quality", "Evidence quality"),
    ("logical_rigor", "Logical rigor"),
    ("rebuttal_strength", "Rebuttal strength"),
    ("risk_awareness", "Risk awareness"),
)


def anomaly_flags(ratios: pd.DataFrame) -> list[str]:
    """Warning text for anomaly flags on the latest fiscal year."""
    if ratios.empty:
        return []
    latest = ratios.iloc[-1]
    year = _year(latest.get("fy"))
    prefix = f"FY{year}: " if year else ""
    flags: list[str] = []
    if _flag(latest.get("margin_drop")):
        flags.append(f"{prefix}a margin fell more than 3 points from the prior year")
    if _flag(latest.get("fcf_negative")):
        flags.append(f"{prefix}free cash flow is negative")
    if _flag(latest.get("debt_to_equity_rising")):
        flags.append(f"{prefix}debt-to-equity rose for two years in a row")
    return flags


def revenue_chart(ratios: pd.DataFrame) -> go.Figure | None:
    """Annual revenue in billions of dollars."""
    return _bar(ratios, "revenue", "Revenue", "USD billions", scale=1e9)


def fcf_chart(ratios: pd.DataFrame) -> go.Figure | None:
    """Annual free cash flow in billions of dollars."""
    return _bar(ratios, "free_cash_flow", "Free cash flow", "USD billions", scale=1e9)


def leverage_chart(ratios: pd.DataFrame) -> go.Figure | None:
    """Annual debt-to-equity."""
    return _line(ratios, [("debt_to_equity", "Debt to equity", BULL_COLOR)], "Debt to equity", "Ratio")


def margins_chart(ratios: pd.DataFrame) -> go.Figure | None:
    """Gross, operating, and net margin in percent."""
    return _line(
        ratios,
        [
            ("gross_margin", "Gross", "#1f4e79"),
            ("operating_margin", "Operating", BULL_COLOR),
            ("net_margin", "Net", BEAR_COLOR),
        ],
        "Margins",
        "Percent",
        scale=100,
    )


def price_chart(prices: pd.DataFrame) -> go.Figure | None:
    """Daily price and the drawdown from the running peak."""
    if prices.empty or "close" not in prices.columns:
        return None
    frame = prices.dropna(subset=["close"]).sort_values("date")
    if frame.empty:
        return None
    close = frame["close"].astype(float)
    drawdown = close / close.cummax() - 1
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.06,
    )
    figure.add_trace(go.Scatter(x=frame["date"], y=close, name="Price", line={"color": "#1f4e79"}), row=1, col=1)
    figure.add_trace(
        go.Scatter(x=frame["date"], y=drawdown, name="Drawdown", fill="tozeroy", line={"color": BEAR_COLOR}),
        row=2,
        col=1,
    )
    figure.update_layout(title="Price and drawdown", margin={"l": 40, "r": 20, "t": 50, "b": 30}, legend={"orientation": "h"})
    figure.update_yaxes(title_text="Price", row=1, col=1)
    figure.update_yaxes(title_text="Drawdown", tickformat=".0%", row=2, col=1)
    return figure


def sentiment_chart(sentiment: pd.DataFrame) -> go.Figure | None:
    """Current and prior MD&A tone per 1,000 words."""
    if sentiment.empty:
        return None
    figure = go.Figure()
    figure.add_trace(go.Bar(name="This year", x=sentiment["category"], y=sentiment["current_per_1000"], marker_color=BULL_COLOR))
    figure.add_trace(go.Bar(name="Prior year", x=sentiment["category"], y=sentiment["prior_per_1000"], marker_color="#7f8c8d"))
    figure.update_layout(
        barmode="group",
        title="MD&A tone",
        yaxis_title="Words per 1,000",
        margin={"l": 40, "r": 20, "t": 50, "b": 30},
        legend={"orientation": "h"},
    )
    return figure


def radar_chart(outcome: JudgeOutcome) -> go.Figure:
    """Rubric scores for Bull and Bear, mapped back from Side A and Side B."""
    labels = [label for _, label in _RADAR]
    figure = go.Figure()
    figure.add_trace(_radar_trace("Bull", _values(outcome, "bull"), BULL_COLOR))
    figure.add_trace(_radar_trace("Bear", _values(outcome, "bear"), BEAR_COLOR))
    figure.update_layout(
        polar={"radialaxis": {"range": [0, 10], "visible": True}},
        showlegend=True,
        margin={"l": 40, "r": 40, "t": 40, "b": 30},
        legend={"orientation": "h"},
    )
    figure.update_traces(theta=labels + [labels[0]])
    return figure


def winner_label(outcome: JudgeOutcome) -> str:
    """Map the blinded winner back to Bull, Bear, or Draw."""
    if outcome.verdict.winner == "draw":
        return "Draw"
    side = outcome.side_a if outcome.verdict.winner == "A" else outcome.side_b
    return "Bull" if side == "bull" else "Bear"


def backtest_return_chart(results: pd.DataFrame) -> go.Figure | None:
    """90-day forward return for each ticker, colored by verdict."""
    if results.empty or "forward_return_90d" not in results.columns or "ticker" not in results.columns:
        return None
    plot = results.copy()
    plot["forward_return_90d"] = pd.to_numeric(plot["forward_return_90d"], errors="coerce")
    plot = plot.dropna(subset=["forward_return_90d"])
    if plot.empty:
        return None
    verdicts = plot["verdict"].astype(str) if "verdict" in plot.columns else pd.Series("", index=plot.index)
    figure = go.Figure()
    colors = {"bull": BULL_COLOR, "bear": BEAR_COLOR, "draw": "#7f8c8d"}
    ordered = [name for name in ("bull", "bear", "draw") if (verdicts == name).any()]
    ordered.extend(name for name in verdicts.unique() if name not in ordered and name not in {"", "nan"})
    if not ordered:
        ordered = [""]
    for name in ordered:
        group = plot[verdicts == name]
        figure.add_trace(
            go.Bar(
                x=group["ticker"].tolist(),
                y=group["forward_return_90d"].astype(float).tolist(),
                name=(name.title() if name else "Unscored"),
                marker_color=colors.get(name, "#7f8c8d"),
            )
        )
    figure.update_layout(
        barmode="group",
        yaxis_tickformat=".0%",
        yaxis_title="90-day return",
        margin={"l": 40, "r": 20, "t": 30, "b": 30},
        legend={"orientation": "h", "title": {"text": "Verdict"}},
    )
    return figure


def _radar_trace(name: str, values: list[float], color: str) -> go.Scatterpolar:
    closed = values + [values[0]]
    return go.Scatterpolar(r=closed, name=name, fill="toself", line={"color": color})


def _values(outcome: JudgeOutcome, side: Side) -> list[float]:
    score = _score_for(outcome, side)
    return [float(getattr(score, field)) for field, _ in _RADAR]


def _score_for(outcome: JudgeOutcome, side: Side) -> JudgeScore:
    label = "A" if outcome.side_a == side else "B"
    for score in outcome.verdict.scores:
        if score.side == label:
            return score
    raise ValueError(f"Verdict has no score for side {label}.")


def _bar(ratios: pd.DataFrame, column: str, title: str, y_title: str, *, scale: float) -> go.Figure | None:
    frame = _ready(ratios, column)
    if frame is None:
        return None
    figure = go.Figure(go.Bar(x=_labels(frame), y=frame[column].astype(float) / scale, marker_color="#1f4e79"))
    figure.update_layout(title=title, yaxis_title=y_title, margin={"l": 40, "r": 20, "t": 50, "b": 30})
    return figure


def _line(
    ratios: pd.DataFrame,
    series: list[tuple[str, str, str]],
    title: str,
    y_title: str,
    *,
    scale: float = 1,
) -> go.Figure | None:
    usable = [item for item in series if _ready(ratios, item[0]) is not None]
    if not usable:
        return None
    figure = go.Figure()
    labels = _labels(ratios)
    for column, name, color in usable:
        values = pd.to_numeric(ratios[column], errors="coerce") * scale
        figure.add_trace(go.Scatter(x=labels, y=values, name=name, mode="lines+markers", line={"color": color}))
    figure.update_layout(title=title, yaxis_title=y_title, margin={"l": 40, "r": 20, "t": 50, "b": 30}, legend={"orientation": "h"})
    return figure


def _ready(ratios: pd.DataFrame, column: str) -> pd.DataFrame | None:
    if ratios.empty or column not in ratios.columns:
        return None
    values = pd.to_numeric(ratios[column], errors="coerce")
    if not values.notna().any():
        return None
    return ratios


def _labels(ratios: pd.DataFrame) -> list[str]:
    if "fy" not in ratios.columns:
        return [str(index) for index in ratios.index]
    return [f"FY{int(year)}" if pd.notna(year) else "" for year in ratios["fy"]]


def _year(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    try:
        return str(int(cast(int | float | str, value)))
    except (TypeError, ValueError):
        return ""


def _flag(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return bool(value)
