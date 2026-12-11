"""Position-bias agreement and the 90-day backtest, with the network mocked out."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from app.charts import backtest_return_chart
from src.agents.judge import JudgeOutcome
from src.agents.llm import MockLLM
from src.agents.schemas import AgentTurn, Argument, JudgeScore, Verdict
from src.eval.backtest import (
    DEFAULT_TICKERS,
    directional_hit,
    forward_return,
    load_results,
    run_backtest,
)
from src.eval.position_bias import DebateCase, load_position_bias, mapped_winner, run_position_bias
from src.rag.evidence import EvidenceItem, EvidencePack

_RATIONALE = "Side A tied its claims to the filing. Side B added little new. The gap was still clear."
_BULL_CLAIM = "Cash conversion stayed high in the opening."


def _scores() -> list[JudgeScore]:
    shared = dict(evidence_quality=8, logical_rigor=7, rebuttal_strength=6, risk_awareness=5)
    return [JudgeScore(side="A", **shared), JudgeScore(side="B", **shared)]


def _verdict(winner: str, confidence: float = 0.7) -> Verdict:
    return Verdict(winner=winner, confidence=confidence, rationale=_RATIONALE, scores=_scores())  # type: ignore[arg-type]


def _outcome(winner: str, side_a: str, confidence: float) -> JudgeOutcome:
    side_b = "bear" if side_a == "bull" else "bull"
    return JudgeOutcome(
        verdict=_verdict(winner, confidence),
        side_a=side_a,  # type: ignore[arg-type]
        side_b=side_b,  # type: ignore[arg-type]
    )


def _turn(side: str, claim: str) -> AgentTurn:
    return AgentTurn(
        side=side,  # type: ignore[arg-type]
        round="opening",
        arguments=[Argument(claim=claim, evidence_ids=["E1"], reasoning="The filing states this.")],
        rebuttal_to=[],
    )


def _case(ticker: str) -> DebateCase:
    pack = EvidencePack(
        ticker=ticker,
        items=[EvidenceItem(id="E1", kind="chunk", text="Revenue was 180.", ticker=ticker)],
    )
    transcript = (
        _turn("bull", _BULL_CLAIM),
        _turn("bear", "A lawsuit is still open."),
    )
    return DebateCase(ticker=ticker, evidence=pack, transcript=transcript)


def _prices(entry: float, exit_px: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-16", "2024-04-15"]), "close": [entry, exit_px]}
    )


def test_default_universe_has_twenty_tickers() -> None:
    assert len(DEFAULT_TICKERS) == 20
    assert len(set(DEFAULT_TICKERS)) == 20
    assert all(ticker.isupper() for ticker in DEFAULT_TICKERS)


def test_mapped_winner_follows_the_real_side() -> None:
    assert mapped_winner(_outcome("A", "bull", 0.8)) == "bull"
    assert mapped_winner(_outcome("A", "bear", 0.8)) == "bear"
    assert mapped_winner(_outcome("B", "bear", 0.8)) == "bull"
    assert mapped_winner(_outcome("draw", "bull", 0.4)) == "draw"


def test_swapped_sides_agree_on_the_real_winner(tmp_path: Path) -> None:
    script = [
        _verdict("A"),  # AAA, bull is A -> bull
        _verdict("B"),  # AAA, bear is A -> bull
        _verdict("A"),  # BBB, bull is A -> bull
        _verdict("A"),  # BBB, bear is A -> bear
        _verdict("draw"),
        _verdict("draw"),
    ]
    model = MockLLM(script)
    path = tmp_path / "position_bias.csv"
    report = run_position_bias(
        ["AAA", "BBB", "CCC"],
        llm=model,
        load_case=_case,
        output_path=path,
    )
    assert report.n == 3
    assert report.n_agree == 2
    assert report.agreement_rate == pytest.approx(2 / 3)
    first, second = model.calls[0], model.calls[1]
    assert first.temperature == 0.0
    assert "bull" not in first.system.lower()
    assert "bear" not in second.system.lower()
    assert first.user.index("Side A, opening:") < first.user.index(_BULL_CLAIM)
    assert second.user.index("Side B, opening:") < second.user.index(_BULL_CLAIM)
    loaded = load_position_bias(path)
    assert loaded is not None
    assert float(pd.to_numeric(loaded["agrees"]).mean()) == pytest.approx(2 / 3)
    assert loaded.loc[loaded["ticker"] == "AAA", "error"].iloc[0] == ""


def test_failed_ticker_is_left_out_of_the_agreement_rate(tmp_path: Path) -> None:
    def load_case(ticker: str) -> DebateCase:
        if ticker == "BAD":
            raise RuntimeError("missing transcript")
        return _case(ticker)

    report = run_position_bias(
        ["AAA", "BAD"],
        llm=MockLLM([_verdict("A"), _verdict("B")]),
        load_case=load_case,
        output_path=tmp_path / "position_bias.csv",
    )
    assert report.agreement_rate == 1.0
    assert report.n == 1
    failed = report.rows.loc[report.rows["ticker"] == "BAD", "error"].iloc[0]
    assert failed == "missing transcript"


def test_forward_return_uses_the_first_session_and_ninety_days() -> None:
    prices = _prices(100.0, 110.0)
    assert forward_return(prices, "2024-01-16") == pytest.approx(0.10)
    # Filing date before the first close in the series. The window starts on that close.
    assert forward_return(prices, "2024-01-14") == pytest.approx(0.10)
    assert forward_return(pd.DataFrame({"date": [], "close": []}), "2024-01-16") is None


def test_incomplete_window_is_missing() -> None:
    short = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-16", "2024-04-04"]), "close": [100.0, 110.0]}
    )
    ok = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-16", "2024-04-05"]), "close": [100.0, 110.0]}
    )
    assert forward_return(short, "2024-01-16") is None
    assert forward_return(ok, "2024-01-16") == pytest.approx(0.10)


def test_directional_hit_ignores_draws_and_flat_prices() -> None:
    assert directional_hit("bull", 0.1) == 1.0
    assert directional_hit("bull", 0.0) == 0.0
    assert directional_hit("bear", -0.05) == 1.0
    assert directional_hit("bear", 0.0) == 0.0
    assert directional_hit("draw", 0.1) is None
    assert directional_hit("bull", None) is None


def test_backtest_summary_and_csv(tmp_path: Path) -> None:
    outcomes = {
        "AAA": ("2024-01-16", _outcome("A", "bull", 0.8)),
        "BBB": ("2024-01-16", _outcome("A", "bear", 0.6)),
        "CCC": ("2024-01-16", _outcome("draw", "bull", 0.4)),
    }
    closes = {"AAA": (100.0, 110.0), "BBB": (200.0, 180.0), "CCC": (100.0, 110.0)}

    def research(ticker: str) -> tuple[str, JudgeOutcome]:
        if ticker == "BAD":
            raise RuntimeError("no filing")
        return outcomes[ticker]

    def price_history(ticker: str, filing_date: str) -> pd.DataFrame:
        assert filing_date == "2024-01-16"
        entry, exit_px = closes[ticker]
        return _prices(entry, exit_px)

    path = tmp_path / "results.csv"
    summary = run_backtest(
        ["AAA", "BBB", "CCC", "BAD"],
        research=research,
        price_history=price_history,
        output_path=path,
    )
    assert summary.n == 4
    assert summary.n_with_return == 3
    assert summary.n_scored == 2
    assert summary.hit_rate == 1.0
    assert summary.bull_avg_return == pytest.approx(0.10)
    assert summary.bear_avg_return == pytest.approx(-0.10)
    assert summary.correlation == pytest.approx(_expected_correlation())
    assert summary.rows.loc[summary.rows["ticker"] == "BAD", "error"].iloc[0] == "no filing"
    assert load_results(tmp_path / "missing.csv") is None
    reloaded = load_results(path)
    assert reloaded is not None
    assert list(reloaded.columns) == [
        "ticker",
        "filing_date",
        "verdict",
        "confidence",
        "forward_return_90d",
        "hit",
        "error",
    ]
    from src.eval.backtest import summarize_backtest

    again = summarize_backtest(reloaded)
    assert again.hit_rate == 1.0
    assert again.bull_avg_return == pytest.approx(0.10)
    assert reloaded.loc[reloaded["ticker"] == "AAA", "error"].iloc[0] == ""
    assert reloaded.loc[reloaded["ticker"] == "CCC", "hit"].iloc[0] == ""


def test_backtest_chart_needs_a_return() -> None:
    blank = pd.DataFrame({"ticker": ["AAA"], "verdict": ["bull"], "forward_return_90d": [math.nan]})
    assert backtest_return_chart(blank) is None
    filled = pd.DataFrame({"ticker": ["AAA", "BBB"], "verdict": ["bull", "bear"], "forward_return_90d": [0.1, -0.2]})
    figure = backtest_return_chart(filled)
    assert figure is not None
    assert [trace.name for trace in figure.data] == ["Bull", "Bear"]


def test_notebook_states_the_limitations() -> None:
    text = Path("notebooks/backtest_analysis.ipynb").read_text(encoding="utf-8").lower()
    assert "small sample" in text
    assert "look-ahead" in text
    assert "transaction cost" in text


def _expected_correlation() -> float:
    xs = [1.0, -1.0, 0.0]
    ys = [0.10, -0.10, 0.10]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / (len(xs) - 1)
    var_x = sum((x - mean_x) ** 2 for x in xs) / (len(xs) - 1)
    var_y = sum((y - mean_y) ** 2 for y in ys) / (len(ys) - 1)
    return cov / math.sqrt(var_x * var_y)
