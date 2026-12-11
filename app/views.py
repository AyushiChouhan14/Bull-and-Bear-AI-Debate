"""Page bodies for the debate, dashboard, filings, and evaluation."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import streamlit as st

from app.charts import (
    anomaly_flags,
    backtest_return_chart,
    fcf_chart,
    leverage_chart,
    margins_chart,
    price_chart,
    radar_chart,
    revenue_chart,
    sentiment_chart,
    winner_label,
)
from app.research import ResearchResult
from app.ui import empty_state
from src.agents.schemas import AgentTurn
from src.eval.backtest import load_results, summarize_backtest
from src.eval.position_bias import load_position_bias, summarize_bias
from src.rag.evidence import EvidenceItem

_ROUND_ORDER = ("opening", "rebuttal", "closing")


def render_home(result: ResearchResult | None) -> None:
    """Short introduction and the latest winner, when a run is in memory."""
    st.title("Bull vs Bear AI Debate")
    st.write(
        "Two agents argue from a company's SEC filings and computed metrics. "
        "A judge scores the debate, and a verifier checks that each claim cites the evidence pack."
    )
    if result is None:
        empty_state()
        return
    st.subheader(result.ticker)
    st.write(f"Winner: {winner_label(result.outcome)}")
    st.caption(f"{result.provider} · {result.rounds} round{'s' if result.rounds != 1 else ''}")
    st.write("Open Debate, Dashboard, or Filing Insights for the full result.")


def render_debate(result: ResearchResult | None) -> None:
    """Bull and Bear columns, evidence chips, and the verdict card."""
    st.title("Debate")
    if result is None:
        empty_state()
        return
    st.caption(f"{result.ticker} · {result.dossier.parsed.raw.current_form} filed {result.dossier.parsed.raw.current_date}")
    by_id = {item.id: item for item in result.evidence.items}
    grouped = _by_round(result.turns)
    for round_name in _ROUND_ORDER:
        pair = grouped.get(round_name)
        if not pair:
            continue
        st.subheader(round_name.capitalize())
        bull_col, bear_col = st.columns(2)
        with bull_col:
            _render_side("Bull", pair.get("bull"), by_id, "#1f8a4c")
        with bear_col:
            _render_side("Bear", pair.get("bear"), by_id, "#c0392b")
    _render_verdict(result)


def render_dashboard(result: ResearchResult | None) -> None:
    """Ratio charts, price and drawdown, and anomaly warnings."""
    st.title("Dashboard")
    if result is None:
        empty_state()
        return
    ratios = result.dossier.ratios
    flags = anomaly_flags(ratios)
    if flags:
        for flag in flags:
            st.warning(flag)
    else:
        st.caption("No anomaly flags on the latest fiscal year.")
    left, right = st.columns(2)
    _show(left, revenue_chart(ratios))
    _show(right, margins_chart(ratios))
    left, right = st.columns(2)
    _show(left, fcf_chart(ratios))
    _show(right, leverage_chart(ratios))
    if result.price_note:
        st.warning(result.price_note)
    stats = result.dossier.price_stats
    metric_cols = st.columns(3)
    metric_cols[0].metric("1-year return", _percent(stats.get("one_year_return")))
    metric_cols[1].metric("Volatility", _percent(stats.get("volatility")))
    metric_cols[2].metric("Max drawdown", _percent(stats.get("max_drawdown")))
    _show(st, price_chart(result.dossier.prices))


def render_filings(result: ResearchResult | None) -> None:
    """Risk-drift table and the MD&A tone comparison."""
    st.title("Filing Insights")
    if result is None:
        empty_state()
        return
    if result.filings_note:
        st.info(result.filings_note)
    st.subheader("Risk drift")
    counts = result.dossier.risk_counts
    count_cols = st.columns(4)
    for column, label in zip(count_cols, ("NEW", "CHANGED", "UNCHANGED", "REMOVED")):
        column.metric(label, int(counts.get(label, 0)))
    selected = st.multiselect(
        "Labels",
        ["NEW", "CHANGED", "REMOVED"],
        default=["NEW", "CHANGED", "REMOVED"],
    )
    risk = result.dossier.risk
    if risk.empty:
        st.info("No risk paragraphs were available to compare.")
    else:
        view = risk[risk["label"].isin(selected)] if selected else risk.iloc[0:0]
        if view.empty:
            st.info("No risk paragraphs match this filter.")
        else:
            shown = view.loc[:, ["label", "similarity", "text"]].copy()
            st.dataframe(shown, use_container_width=True, hide_index=True)
    st.subheader("MD&A sentiment")
    chart = sentiment_chart(result.dossier.sentiment)
    if chart is None:
        st.info("MD&A tone could not be compared.")
    else:
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(result.dossier.sentiment, use_container_width=True, hide_index=True)


def render_evaluation(result: ResearchResult | None) -> None:
    """Show saved position-bias agreement and the 90-day backtest."""
    st.title("Evaluation")
    bias = load_position_bias()
    backtest = load_results()
    if bias is None and backtest is None:
        st.info(
            "No saved evaluation yet. From the project folder, run "
            "`python -m src.eval.position_bias` and `python -m src.eval.backtest`. "
            "Those commands write data/position_bias.csv and data/results.csv."
        )
    if bias is not None:
        _render_bias(bias)
    if backtest is not None:
        _render_backtest(backtest)
    st.caption(
        "Educational check only. The sample is small, returns ignore transaction costs, "
        "and company facts pulled today can include periods filed after the 10-K."
    )
    if result is not None:
        st.caption(f"The latest single-ticker run in this session is {result.ticker}.")


def _render_verdict(result: ResearchResult) -> None:
    st.subheader("Verdict")
    winner = winner_label(result.outcome)
    left, right = st.columns([1.1, 1])
    with left:
        st.plotly_chart(radar_chart(result.outcome), use_container_width=True)
    with right:
        st.metric("Winner", winner)
        st.metric("Confidence", f"{result.outcome.verdict.confidence:.0%}")
        st.write(result.outcome.verdict.rationale)
        st.markdown("**Grounding**")
        for item in result.verification.grounding:
            name = "Bull" if item.side == "bull" else "Bear"
            st.write(f"{name}: {item.score:.0%} ({item.supported_claims}/{item.total_claims} claims)")


def _render_side(name: str, turn: AgentTurn | None, by_id: dict[str, EvidenceItem], color: str) -> None:
    st.markdown(f"<h4 style='color:{color};margin-top:0'>{name}</h4>", unsafe_allow_html=True)
    if turn is None:
        st.caption("No speech in this round.")
        return
    for argument in turn.arguments:
        st.markdown(f"**{argument.claim}**")
        st.caption(argument.reasoning)
        for evidence_id in argument.evidence_ids:
            item = by_id.get(evidence_id)
            with st.expander(evidence_id):
                if item is None:
                    st.write("This id is not in the evidence pack.")
                else:
                    st.caption(f"{item.kind} · {item.section} · {item.filing_date}".strip(" ·"))
                    st.write(item.text)
    if turn.rebuttal_to:
        st.caption("Rebuttal to: " + "; ".join(turn.rebuttal_to))


def _by_round(turns: list[AgentTurn]) -> dict[str, dict[str, AgentTurn]]:
    grouped: dict[str, dict[str, AgentTurn]] = {}
    for turn in turns:
        grouped.setdefault(turn.round, {})[turn.side] = turn
    return grouped


def _show(target: Any, figure: Any) -> None:
    if figure is None:
        target.info("Not enough data for this chart.")
        return
    target.plotly_chart(figure, use_container_width=True)


def _render_bias(frame: pd.DataFrame) -> None:
    report = summarize_bias(frame)
    st.subheader("Position bias")
    st.metric("Agreement rate", _percent(report.agreement_rate))
    st.caption(
        f"{report.n_agree} of {report.n} transcripts picked the same real side "
        "when Side A was swapped. Agreement compares bull, bear, or draw, not the letter A or B."
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)


def _render_backtest(frame: pd.DataFrame) -> None:
    summary = summarize_backtest(frame)
    st.subheader("Backtest")
    st.caption(
        "Each row is the latest 10-K. A bull hit is a positive 90-day return and a bear hit is a "
        f"negative one. Hit rate uses {summary.n_scored} directional verdicts with a complete window. "
        "Correlation is Pearson, with bull = +1, draw = 0, and bear = -1."
    )
    hit, bull, bear, corr = st.columns(4)
    hit.metric("Hit rate", _percent(summary.hit_rate))
    bull.metric("Bull avg return", _percent(summary.bull_avg_return))
    bear.metric("Bear avg return", _percent(summary.bear_avg_return))
    corr.metric("Correlation", _number(summary.correlation))
    _show(st, backtest_return_chart(summary.rows))
    st.dataframe(_display_backtest(summary.rows), use_container_width=True, hide_index=True)


def _display_backtest(frame: pd.DataFrame) -> pd.DataFrame:
    shown = frame.copy()
    shown["confidence"] = pd.to_numeric(shown["confidence"], errors="coerce").map(_percent)
    shown["forward_return_90d"] = pd.to_numeric(shown["forward_return_90d"], errors="coerce").map(_percent)
    shown["hit"] = shown["hit"].map(_hit_label)
    return shown


def _hit_label(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return ""
    try:
        number = float(cast(int | float | str, value))
    except (TypeError, ValueError):
        return ""
    if pd.isna(number):
        return ""
    return "yes" if number >= 1 else "no"


def _number(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    try:
        return f"{float(cast(int | float | str, value)):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _percent(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    try:
        return f"{float(cast(int | float | str, value)):.1%}"
    except (TypeError, ValueError):
        return "n/a"
