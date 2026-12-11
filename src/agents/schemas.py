"""Pydantic models for Bull, Bear, and Judge outputs."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SENTENCE_END = re.compile(r"[.!?]+")

Side = Literal["bull", "bear"]
RoundName = Literal["opening", "rebuttal", "closing"]
JudgeSide = Literal["A", "B"]
Winner = Literal["A", "B", "draw"]


class Argument(BaseModel):
    """One claim that cites evidence ids."""

    model_config = ConfigDict(frozen=True)

    claim: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    reasoning: str = Field(min_length=1)

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_present(cls, values: list[str]) -> list[str]:
        """Reject a blank citation id."""
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("evidence_ids cannot contain a blank id.")
        return cleaned


class AgentTurn(BaseModel):
    """One Bull or Bear speech in a named round."""

    model_config = ConfigDict(frozen=True)

    side: Side
    round: RoundName
    arguments: list[Argument] = Field(min_length=1)
    rebuttal_to: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def rebuttal_matches_round(self) -> AgentTurn:
        """The opening has nothing to answer. Later rounds name the claims they answer."""
        if self.round == "opening" and self.rebuttal_to:
            raise ValueError("The opening round must leave rebuttal_to empty.")
        if self.round != "opening" and not self.rebuttal_to:
            raise ValueError("Rebuttal and closing must list the opponent claims in rebuttal_to.")
        return self


class JudgeScore(BaseModel):
    """Rubric scores for one anonymized side. Each score is from 1 to 10."""

    model_config = ConfigDict(frozen=True)

    side: JudgeSide
    evidence_quality: int = Field(ge=1, le=10)
    logical_rigor: int = Field(ge=1, le=10)
    rebuttal_strength: int = Field(ge=1, le=10)
    risk_awareness: int = Field(ge=1, le=10)


class Verdict(BaseModel):
    """Judge result. Sides stay A and B so the judge can be shown either order."""

    model_config = ConfigDict(frozen=True)

    winner: Winner
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)
    scores: list[JudgeScore] = Field(min_length=2, max_length=2)

    @field_validator("rationale")
    @classmethod
    def rationale_is_three_sentences(cls, value: str) -> str:
        """The judge explains the result in exactly three sentences."""
        count = len([part for part in _SENTENCE_END.split(value.strip()) if part.strip()])
        if count != 3:
            raise ValueError(f"Rationale must be exactly 3 sentences, got {count}.")
        return value.strip()

    @model_validator(mode="after")
    def one_score_per_side(self) -> Verdict:
        """Require a score for side A and a score for side B."""
        sides = sorted(score.side for score in self.scores)
        if sides != ["A", "B"]:
            raise ValueError("Verdict needs one JudgeScore for side A and one for side B.")
        return self
