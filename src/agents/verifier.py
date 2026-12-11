"""Check that each claim cites real evidence and real numbers."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.agents.debate import SupportsGenerate
from src.agents.schemas import AgentTurn, Argument, RoundName, Side
from src.rag.evidence import EvidencePack

logger = logging.getLogger(__name__)

NUMBER_REL_TOL = 0.01
NUMBER_ABS_TOL = 0.05
_NUMBER = re.compile(r"(?<!\w)([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%)?")


class VerifierError(RuntimeError):
    """Raised when the optional semantic checker returns an unusable reply."""


class FlaggedClaim(BaseModel):
    """One argument that failed a grounding check."""

    model_config = ConfigDict(frozen=True)

    side: Side
    round: RoundName
    claim: str
    evidence_ids: list[str]
    reasons: list[str] = Field(min_length=1)


class GroundingScore(BaseModel):
    """Supported claims divided by all claims for one side."""

    model_config = ConfigDict(frozen=True)

    side: Side
    supported_claims: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)


class VerificationReport(BaseModel):
    """Per-side grounding scores and every claim that failed a check."""

    model_config = ConfigDict(frozen=True)

    grounding: list[GroundingScore]
    flagged: list[FlaggedClaim]


class SemanticSupport(BaseModel):
    """LLM decision that the cited text supports the claim."""

    model_config = ConfigDict(frozen=True)

    supported: bool
    reason: str = Field(min_length=1)


def verify_debate(
    evidence: EvidencePack,
    transcript: Sequence[AgentTurn],
    llm: SupportsGenerate | None = None,
    *,
    temperature: float = 0.0,
) -> VerificationReport:
    """Score how many claims are grounded in the evidence pack.

    Every cited id must exist. Every number in the claim must appear in the
    cited text within a small tolerance. When llm is set, claims that pass
    those checks are also sent to a semantic support checker.
    """
    by_id = {item.id: item.text for item in evidence.items}
    flagged: list[FlaggedClaim] = []
    supported = {"bull": 0, "bear": 0}
    totals = {"bull": 0, "bear": 0}
    for turn in transcript:
        for argument in turn.arguments:
            totals[turn.side] += 1
            reasons = _citation_reasons(argument, by_id)
            if not reasons and llm is not None:
                reasons.extend(_semantic_reasons(argument, by_id, llm, temperature))
            if reasons:
                flagged.append(
                    FlaggedClaim(
                        side=turn.side,
                        round=turn.round,
                        claim=argument.claim,
                        evidence_ids=list(argument.evidence_ids),
                        reasons=reasons,
                    )
                )
                continue
            supported[turn.side] += 1
    grounding = [_score(side, supported[side], totals[side]) for side in ("bull", "bear")]
    logger.info(
        "Grounding bull=%.2f bear=%.2f flagged=%s",
        grounding[0].score,
        grounding[1].score,
        len(flagged),
    )
    return VerificationReport(grounding=grounding, flagged=flagged)


def _score(side: Side, supported_claims: int, total_claims: int) -> GroundingScore:
    score = 0.0 if total_claims == 0 else supported_claims / total_claims
    return GroundingScore(
        side=side,
        supported_claims=supported_claims,
        total_claims=total_claims,
        score=score,
    )


def _citation_reasons(argument: Argument, by_id: dict[str, str]) -> list[str]:
    reasons: list[str] = []
    found: list[str] = []
    for evidence_id in argument.evidence_ids:
        text = by_id.get(evidence_id)
        if text is None:
            reasons.append(f"Evidence id {evidence_id} is not in the pack.")
            continue
        found.append(text)
    reasons.extend(_number_reasons(argument.claim, "\n".join(found)))
    return reasons


def _number_reasons(claim: str, evidence_text: str) -> list[str]:
    evidence_numbers = _numbers(evidence_text)
    reasons: list[str] = []
    for token in _numbers(claim):
        if any(_numbers_match(token, other) for other in evidence_numbers):
            continue
        reasons.append(f"Number {token.raw} in the claim is not in the cited evidence.")
    return reasons


def _semantic_reasons(
    argument: Argument,
    by_id: dict[str, str],
    llm: SupportsGenerate,
    temperature: float,
) -> list[str]:
    cited = "\n".join(by_id[evidence_id] for evidence_id in argument.evidence_ids)
    system = (
        "You check whether the cited evidence supports a claim. "
        "Use only the cited text. "
        'Reply with one JSON object {"supported": true or false, "reason": "why"}.'
    )
    user = f"Claim: {argument.claim}\n\nCited evidence:\n{cited}"
    parsed = llm.generate(system, user, json_schema=SemanticSupport, temperature=temperature)
    if not isinstance(parsed, SemanticSupport):
        raise VerifierError("The semantic checker did not return a support decision.")
    if parsed.supported:
        return []
    return [f"Semantic check: {parsed.reason}"]


class NumericToken(BaseModel):
    """One number taken from a claim or from cited text."""

    model_config = ConfigDict(frozen=True)

    raw: str
    value: float
    is_percent: bool


def _numbers(text: str) -> list[NumericToken]:
    tokens: list[NumericToken] = []
    for match in _NUMBER.finditer(text):
        raw_number, percent = match.group(1), match.group(2) or ""
        tokens.append(
            NumericToken(
                raw=f"{raw_number}{percent}",
                value=float(raw_number.replace(",", "")),
                is_percent=bool(percent),
            )
        )
    return tokens


def _numbers_match(claim: NumericToken, evidence: NumericToken) -> bool:
    pairs = [(claim.value, evidence.value)]
    if claim.is_percent and not evidence.is_percent:
        pairs.append((claim.value / 100.0, evidence.value))
    if evidence.is_percent and not claim.is_percent:
        pairs.append((claim.value, evidence.value / 100.0))
    return any(_close(left, right) for left, right in pairs)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=NUMBER_REL_TOL, abs_tol=NUMBER_ABS_TOL)
