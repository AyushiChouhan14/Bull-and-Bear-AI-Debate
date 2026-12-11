"""Three-round Bull versus Bear debate."""

from __future__ import annotations

import logging
from typing import Protocol

from pydantic import BaseModel, ValidationError

from src.agents.llm import LLMClient, MockLLM
from src.agents.prompts import ROUNDS, SIDES, opponent, system_prompt, user_prompt
from src.agents.schemas import AgentTurn, RoundName, Side
from src.rag.evidence import EvidencePack

logger = logging.getLogger(__name__)


class DebateError(RuntimeError):
    """Raised when the debate loop does not receive a valid turn."""


class SupportsGenerate(Protocol):
    """LLMClient and MockLLM both satisfy this."""

    def generate(
        self,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str | BaseModel:
        """Return text, or a model when json_schema is set."""


def run_debate(
    evidence: EvidencePack,
    llm: LLMClient | MockLLM | SupportsGenerate,
    *,
    temperature: float = 0.2,
    rounds: int = 3,
) -> list[AgentTurn]:
    """Run opening, rebuttal, and closing. Bull speaks first in each round.

    `rounds` selects how many of those three rounds run, from the opening forward.
    Each speaker sees their own previous turn and the opponent's previous turn.
    The returned turns are AgentTurn objects in speaking order.
    """
    if rounds < 1 or rounds > len(ROUNDS):
        raise DebateError(f"rounds must be from 1 to {len(ROUNDS)}.")
    turns: list[AgentTurn] = []
    latest: dict[str, AgentTurn] = {}
    for round_name in ROUNDS[:rounds]:
        for side in SIDES:
            system = system_prompt(side, evidence.ticker)
            user = user_prompt(
                evidence,
                side=side,
                round_name=round_name,
                own_previous=latest.get(side),
                opponent_previous=latest.get(opponent(side)),
            )
            logger.info("Debate %s %s for %s", side, round_name, evidence.ticker)
            parsed = llm.generate(system, user, json_schema=AgentTurn, temperature=temperature)
            turn = _as_turn(parsed, side, round_name)
            turns.append(turn)
            latest[side] = turn
    return turns


def _as_turn(parsed: str | BaseModel, side: Side, round_name: RoundName) -> AgentTurn:
    if not isinstance(parsed, AgentTurn):
        raise DebateError("The model did not return an AgentTurn.")
    if parsed.side == side and parsed.round == round_name:
        return parsed
    logger.warning(
        "Model returned side=%s round=%s; storing side=%s round=%s.",
        parsed.side,
        parsed.round,
        side,
        round_name,
    )
    try:
        return AgentTurn.model_validate({**parsed.model_dump(), "side": side, "round": round_name})
    except ValidationError as exc:
        raise DebateError("The model turn does not match the assigned side and round.") from exc
