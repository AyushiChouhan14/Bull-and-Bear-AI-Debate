"""Tests for the research pipeline, charts, and friendly error text."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.charts import anomaly_flags, radar_chart, revenue_chart, winner_label
from app.errors import ResearchError, friendly_message
from app.research import ResearchSources, run_research
from src.agents.debate import DebateError, run_debate
from src.agents.judge import JudgeOutcome
from src.agents.llm import MockLLM
from src.agents.schemas import AgentTurn, Argument, JudgeScore, Verdict
from src.config import load_llm_settings
from src.data.sec_client import SecError
from src.rag.embedder import Embedder
from src.rag.evidence import EvidenceItem, EvidencePack

FIXTURE = Path(__file__).parent / "fixtures" / "sample_10k.html"


def _argument(claim: str) -> Argument:
    return Argument(claim=claim, evidence_ids=["E1"], reasoning="The filing section says so.")


def _opening(side: str, claim: str) -> AgentTurn:
    return AgentTurn(side=side, round="opening", arguments=[_argument(claim)], rebuttal_to=[])  # type: ignore[arg-type]


def _verdict() -> Verdict:
    score = dict(evidence_quality=7, logical_rigor=7, rebuttal_strength=6, risk_awareness=6)
    return Verdict(
        winner="A",
        confidence=0.8,
        rationale="Side A stayed with the filing. Side B had less to add. The gap was modest.",
        scores=[JudgeScore(side="A", **score), JudgeScore(side="B", **score)],
    )


def _sources(filings: pd.DataFrame) -> ResearchSources:
    html = FIXTURE.read_text(encoding="utf-8")
    return ResearchSources(
        ticker_to_cik=lambda ticker: "0000000001",
        get_filings=lambda cik, forms, n: filings,
        download_filing_html=lambda url: html,
        get_company_facts=lambda cik: {"facts": {"us-gaap": {}}},
        get_price_history=lambda ticker: (
            pd.DataFrame({"date": ["2024-01-02", "2024-06-03"], "close": [100.0, 90.0]}),
            {"one_year_return": -0.1, "volatility": 0.2, "max_drawdown": -0.1},
        ),
    )


def _encoder(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32)


def test_research_pipeline_runs_offline_and_names_each_step(tmp_path: Path) -> None:
    """A fixture 10-K can be fetched, embedded, debated, and judged without the network."""
    filings = pd.DataFrame(
        [
            {
                "form": "10-K",
                "filingDate": "2024-11-01",
                "accessionNumber": "1",
                "primaryDocument": "a.htm",
                "url": "https://example.test/a",
            },
            {
                "form": "10-K",
                "filingDate": "2023-11-01",
                "accessionNumber": "2",
                "primaryDocument": "b.htm",
                "url": "https://example.test/b",
            },
        ]
    )
    steps: list[str] = []
    result = run_research(
        "aapl",
        provider="groq",
        rounds=1,
        llm=MockLLM(
            [
                _opening("bull", "Widgets are sold in many countries."),
                _opening("bear", "Supply concentration is the main risk."),
                _verdict(),
            ]
        ),
        embedder=Embedder(encoder=_encoder),
        cache_dir=tmp_path,
        sources=_sources(filings),
        on_step=steps.append,
    )
    assert steps == [
        "Fetching filings",
        "Parsing",
        "Embedding",
        "Analyzing",
        "Debating",
        "Judging",
    ]
    assert result.ticker == "AAPL"
    assert [turn.side for turn in result.turns] == ["bull", "bear"]
    assert result.verification.grounding[0].score == pytest.approx(1.0)
    assert winner_label(result.outcome) in {"Bull", "Bear", "Draw"}
    assert not result.dossier.prices.empty


def test_missing_filings_and_bad_tickers_are_friendly() -> None:
    """An unknown symbol or a company with no 10-K gets a short message."""
    empty = pd.DataFrame(columns=["form", "filingDate", "accessionNumber", "primaryDocument", "url"])
    with pytest.raises(ResearchError, match="No 10-K filings"):
        run_research(
            "msft",
            provider="groq",
            rounds=1,
            llm=MockLLM([]),
            sources=_sources(empty),
        )
    with pytest.raises(ResearchError, match="ticker symbol"):
        run_research("123", provider="groq", rounds=1, llm=MockLLM([]))
    assert "Check the symbol" in friendly_message(SecError("No CIK found for ticker NOPE."))
    assert "No 10-K" in friendly_message(ResearchError("No 10-K filings were found for NOPE."))


def test_dashboard_charts_flag_the_latest_year() -> None:
    """Revenue plots and the latest-year margin flag come from the ratio frame."""
    ratios = pd.DataFrame(
        [
            {
                "fy": 2024,
                "revenue": 180.0,
                "gross_margin": 0.5,
                "operating_margin": 0.2,
                "net_margin": 0.1,
                "free_cash_flow": 25.0,
                "debt_to_equity": 0.67,
                "margin_drop": True,
                "fcf_negative": False,
                "debt_to_equity_rising": False,
            }
        ]
    )
    figure = revenue_chart(ratios)
    assert figure is not None
    assert figure.data[0].y[0] == pytest.approx(180.0 / 1e9)
    assert anomaly_flags(ratios) == ["FY2024: a margin fell more than 3 points from the prior year"]


def test_opening_only_debate_and_provider_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The round control stops after the opening, and the sidebar provider overrides the env."""
    pack = EvidencePack(ticker="AAPL", items=[EvidenceItem(id="E1", kind="chunk", text="Revenue grew.")])
    turns = run_debate(
        pack,
        MockLLM([_opening("bull", "Revenue grew."), _opening("bear", "A risk remains.")]),
        rounds=1,
    )
    assert [turn.round for turn in turns] == ["opening", "opening"]
    with pytest.raises(DebateError, match="rounds"):
        run_debate(pack, MockLLM([]), rounds=0)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")
    settings = load_llm_settings(tmp_path / "missing.env", provider="ollama")
    assert settings.provider == "ollama"
    assert settings.ollama_model == "llama3.1"


def test_radar_uses_bull_and_bear_names() -> None:
    """Blinded A/B scores are drawn under the real Bull and Bear names."""
    score = dict(evidence_quality=8, logical_rigor=6, rebuttal_strength=5, risk_awareness=4)
    verdict = Verdict(
        winner="B",
        confidence=0.6,
        rationale="Side B answered the strongest point. Side A cited less. The scores reflect that gap.",
        scores=[JudgeScore(side="A", **score), JudgeScore(side="B", **{**score, "evidence_quality": 9})],
    )
    outcome = JudgeOutcome(verdict=verdict, side_a="bear", side_b="bull")
    figure = radar_chart(outcome)
    assert [trace.name for trace in figure.data] == ["Bull", "Bear"]
    assert winner_label(outcome) == "Bull"
