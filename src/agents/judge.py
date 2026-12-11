"""Judge agent that scores both sides on a fixed rubric."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from src.agents.debate import SupportsGenerate
from src.agents.prompts import judge_system_prompt, judge_user_prompt, opponent
from src.agents.schemas import AgentTurn, JudgeSide, Side, Verdict
from src.rag.evidence import EvidencePack

logger = logging.getLogger(__name__)


class JudgeError(RuntimeError):
    """Raised when the judge does not return a Verdict."""


class JudgeOutcome(BaseModel):
    """Blinded verdict and the real side hidden behind each label."""

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    side_a: Side
    side_b: Side


def judge_debate(
    evidence: EvidencePack,
    transcript: Sequence[AgentTurn],
    llm: SupportsGenerate,
    *,
    temperature: float = 0.0,
    rng: random.Random | None = None,
    side_a: Side | None = None,
) -> JudgeOutcome:
    """Score the transcript with sides labeled Side A and Side B.

    The real bull and bear names are not shown. Which side is A is random
    unless side_a is set. Turns stay in speaking order so rebuttals remain readable.
    """
    assigned_a = _choose_side_a(rng, side_a)
    labels: dict[Side, JudgeSide] = {assigned_a: "A", opponent(assigned_a): "B"}
    system = judge_system_prompt()
    user = judge_user_prompt(evidence, _render_transcript(transcript, labels))
    logger.info("Judging %s with side A as %s", evidence.ticker, assigned_a)
    parsed = llm.generate(system, user, json_schema=Verdict, temperature=temperature)
    if not isinstance(parsed, Verdict):
        raise JudgeError("The judge did not return a Verdict.")
    return JudgeOutcome(verdict=parsed, side_a=assigned_a, side_b=opponent(assigned_a))


def _choose_side_a(rng: random.Random | None, side_a: Side | None) -> Side:
    if side_a is not None:
        return side_a
    chooser = rng if rng is not None else random.Random()
    return chooser.choice(("bull", "bear"))


def _render_transcript(transcript: Sequence[AgentTurn], labels: dict[Side, JudgeSide]) -> str:
    lines = ["Transcript. The speakers are Side A and Side B."]
    for turn in transcript:
        lines.append(f"Side {labels[turn.side]}, {turn.round}:")
        for argument in turn.arguments:
            cited = ", ".join(argument.evidence_ids)
            lines.append(f"Claim: {argument.claim}")
            lines.append(f"Evidence ids: {cited}")
            lines.append(f"Reasoning: {argument.reasoning}")
        if turn.rebuttal_to:
            lines.append("Rebuttal to: " + " | ".join(turn.rebuttal_to))
    return "\n".join(lines)
