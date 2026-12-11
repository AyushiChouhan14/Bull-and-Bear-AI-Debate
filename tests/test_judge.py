"""Tests for the blinded judge and the claim verifier."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from src.agents.judge import JudgeError, judge_debate
from src.agents.llm import MockLLM
from src.agents.schemas import AgentTurn, Argument, JudgeScore, Verdict
from src.agents.verifier import SemanticSupport, verify_debate
from src.rag.evidence import EvidenceItem, EvidencePack


def _scores() -> list[JudgeScore]:
    shared = dict(evidence_quality=8, logical_rigor=7, rebuttal_strength=6, risk_awareness=5)
    return [JudgeScore(side="A", **shared), JudgeScore(side="B", **shared)]


def _verdict() -> Verdict:
    return Verdict(
        winner="A",
        confidence=0.7,
        rationale="Side A tied its claims to the filing. Side B added a figure that was not there. Side A was more careful.",
        scores=_scores(),
    )


def _turn(side: str, round_name: str, claim: str, evidence_ids: list[str] | None = None) -> AgentTurn:
    rebuttal = [] if round_name == "opening" else ["The other side's opening claim."]
    return AgentTurn(
        side=side,  # type: ignore[arg-type]
        round=round_name,  # type: ignore[arg-type]
        arguments=[
            Argument(
                claim=claim,
                evidence_ids=evidence_ids or ["E1"],
                reasoning="This is the stated basis for the claim.",
            )
        ],
        rebuttal_to=rebuttal,
    )


def _pack() -> EvidencePack:
    return EvidencePack(
        ticker="AAPL",
        items=[
            EvidenceItem(id="E1", kind="chunk", text="Revenue grew 50.0% to $180.", section="item_7"),
            EvidenceItem(id="M:revenue_growth_yoy", kind="metric", text="Revenue growth was 0.50."),
        ],
    )


def test_judge_hides_bull_and_bear_and_uses_the_assigned_label() -> None:
    """Side A is the requested real side, and the prompt never uses bull or bear."""
    transcript = [
        _turn("bull", "opening", "Revenue grew 50.0% to $180."),
        _turn("bear", "opening", "A lawsuit remains outstanding."),
    ]
    llm = MockLLM([_verdict()])
    outcome = judge_debate(_pack(), transcript, llm, side_a="bear")

    prompt = llm.calls[0]
    assert prompt.json_schema is Verdict
    assert "evidence_quality" in prompt.system
    assert "logical_rigor" in prompt.system
    assert "rebuttal_strength" in prompt.system
    assert "risk_awareness" in prompt.system
    assert "exactly 3 sentences" in prompt.system
    assert "bull" not in prompt.system.lower()
    assert "bear" not in prompt.system.lower()
    assert "bull" not in prompt.user.lower()
    assert "bear" not in prompt.user.lower()
    assert prompt.user.index("Side B, opening:") < prompt.user.index("Side A, opening:")
    assert "Revenue grew 50.0% to $180." in prompt.user
    assert "[E1]" in prompt.user
    assert outcome.side_a == "bear"
    assert outcome.side_b == "bull"
    assert outcome.verdict.winner == "A"


def test_judge_assignment_follows_the_random_source() -> None:
    """Without an explicit label, side A comes from the supplied random source."""
    rng = random.Random(4)
    expected = random.Random(4).choice(("bull", "bear"))
    outcome = judge_debate(_pack(), [_turn("bull", "opening", "Revenue grew 50.0% to $180.")], MockLLM([_verdict()]), rng=rng)
    assert outcome.side_a == expected
    assert {outcome.side_a, outcome.side_b} == {"bull", "bear"}


def test_judge_rejects_plain_text() -> None:
    """A reply that is not a Verdict stops the judge."""

    class TextLLM:
        def generate(
            self,
            system: str,
            user: str,
            json_schema: type[object] | None = None,
            temperature: float = 0.0,
        ) -> str:
            return "Side A wins."

    with pytest.raises(JudgeError, match="Verdict"):
        judge_debate(_pack(), [_turn("bull", "opening", "Revenue grew 50.0% to $180.")], TextLLM())


def test_rationale_must_be_three_sentences() -> None:
    """A one-sentence explanation is not a verdict."""
    with pytest.raises(ValidationError, match="3 sentences"):
        Verdict(winner="draw", confidence=0.4, rationale="The cases were close.", scores=_scores())


def test_hallucinated_number_and_unknown_id_are_flagged() -> None:
    """A made-up 90% drop is flagged even though the citation id is real."""
    transcript = [
        _turn("bull", "opening", "Revenue grew 50.0% to $180."),
        _turn("bear", "opening", "Revenue fell 90% to $10."),
        _turn("bear", "rebuttal", "The filing never mentions this risk.", ["E99"]),
    ]
    report = verify_debate(_pack(), transcript)
    by_side = {item.side: item for item in report.grounding}

    assert by_side["bull"].supported_claims == 1
    assert by_side["bull"].total_claims == 1
    assert by_side["bull"].score == pytest.approx(1.0)
    assert by_side["bear"].supported_claims == 0
    assert by_side["bear"].total_claims == 2
    assert by_side["bear"].score == pytest.approx(0.0)
    assert [item.claim for item in report.flagged] == [
        "Revenue fell 90% to $10.",
        "The filing never mentions this risk.",
    ]
    assert any("90%" in reason for reason in report.flagged[0].reasons)
    assert any("$10" in reason or "10" in reason for reason in report.flagged[0].reasons)
    assert any("E99" in reason for reason in report.flagged[1].reasons)


def test_percent_and_comma_numbers_match_within_tolerance() -> None:
    """50% matches 0.50, and a comma-grouped dollar amount matches the plain number."""
    pack = EvidencePack(
        ticker="AAPL",
        items=[
            EvidenceItem(id="E1", kind="chunk", text="Margin was 0.50 and revenue was 1650."),
        ],
    )
    transcript = [
        _turn("bull", "opening", "Margin was 50% and revenue was $1,650."),
        _turn("bear", "opening", "Margin was 40%."),
    ]
    report = verify_debate(pack, transcript)
    assert report.grounding[0].score == pytest.approx(1.0)
    assert report.grounding[1].score == pytest.approx(0.0)
    assert report.flagged[0].claim == "Margin was 40%."


def test_semantic_checker_flags_a_claim_the_text_does_not_support() -> None:
    """A claim with a real citation and no bad numbers can still fail the optional checker."""
    transcript = [_turn("bull", "opening", "Demand remains strong according to the filing.")]
    llm = MockLLM([SemanticSupport(supported=False, reason="The text only states revenue growth.")])
    report = verify_debate(_pack(), transcript, llm)

    assert report.grounding[0].score == pytest.approx(0.0)
    assert report.flagged[0].reasons == ["Semantic check: The text only states revenue growth."]
    assert llm.calls[0].json_schema is SemanticSupport
    assert "Revenue grew 50.0%" in llm.calls[0].user
