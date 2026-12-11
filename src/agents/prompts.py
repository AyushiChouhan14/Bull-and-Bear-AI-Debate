"""Prompts for the Bull and Bear debate."""

from __future__ import annotations

from typing import Literal

from src.agents.schemas import AgentTurn, Side
from src.rag.evidence import EvidenceItem, EvidencePack

RoundName = Literal["opening", "rebuttal", "closing"]
ROUNDS: tuple[RoundName, ...] = ("opening", "rebuttal", "closing")
SIDES: tuple[Side, ...] = ("bull", "bear")

# The free Groq plan allows 8,000 tokens per minute, and one debate sends
# several prompts. Keep each evidence section near 6,000 characters.
EVIDENCE_CHAR_BUDGET = 6000
ITEM_CHAR_LIMIT = 700

_RULES = """Rules:
- Use ONLY the evidence pack in the user message. Do not add facts from memory or the web.
- Every argument needs one or more evidence_ids copied from that pack, such as E12 or M:revenue_growth_yoy.
- Be specific with numbers that appear in the cited evidence.
- Directly rebut the opponent's strongest point when an opponent turn is provided.
- In the closing round, admit one genuine weakness in your own case.
- rebuttal_to lists the opponent claims you are answering. Leave it empty in the opening.
- Reply with one JSON object for an AgentTurn. No markdown."""


def system_prompt(side: Side, ticker: str) -> str:
    """Standing instructions for one side of the debate."""
    if side == "bull":
        role = "Bull"
        stance = f"the bullish case for owning {ticker}"
    else:
        role = "Bear"
        stance = f"the bearish case against owning {ticker}"
    return f"You are the {role} analyst. Argue {stance}.\n\n{_RULES}"


def user_prompt(
    evidence: EvidencePack,
    *,
    side: Side,
    round_name: RoundName,
    own_previous: AgentTurn | None,
    opponent_previous: AgentTurn | None,
) -> str:
    """Evidence pack plus the previous turn from each side."""
    return "\n\n".join(
        [
            f"Ticker: {evidence.ticker}",
            f"Your side: {side}",
            f"Round: {round_name}",
            render_evidence(evidence),
            "Your previous turn:\n" + _turn_text(own_previous, "None. This is your first turn."),
            "Opponent's previous turn:\n" + _turn_text(opponent_previous, "None. You speak first."),
            _round_instruction(round_name),
            _turn_shape(side, round_name),
        ]
    )


def render_evidence(pack: EvidencePack) -> str:
    """List citable items that fit the model token budget.

    Metrics come first, then the strongest filing chunks, then risk highlights.
    The model may use these ids and no others.
    """
    header = "Evidence pack (cite only these ids):"
    if not pack.items:
        return header + "\nThe evidence pack is empty."
    lines = [header]
    used = len(header)
    omitted = 0
    for item in _ranked_items(pack):
        body = _clip(item.text, ITEM_CHAR_LIMIT)
        line = f"[{item.id}] ({item.kind}) {body}"
        if used + len(line) + 1 > EVIDENCE_CHAR_BUDGET:
            omitted += 1
            continue
        lines.append(line)
        used += len(line) + 1
    if omitted:
        lines.append(f"{omitted} more items were omitted to fit the model limit.")
    return "\n".join(lines)


def judge_system_prompt() -> str:
    """Rubric for the blinded judge. The prompt does not say which side is bull or bear."""
    return """You are a neutral judge of a two-sided stock debate. The speakers are Side A and Side B.

Use ONLY the evidence pack. Do not add facts from memory or the web.
Score each side from 1 to 10 on evidence_quality, logical_rigor, rebuttal_strength, and risk_awareness.
Pick a winner of A, B, or draw.
Set confidence from 0 to 1.
Write the rationale as exactly 3 sentences.
Reply with one JSON object and no markdown. scores is a list with one object for A and one for B.
{"winner":"A","confidence":0.5,"rationale":"First sentence. Second sentence. Third sentence.","scores":[{"side":"A","evidence_quality":5,"logical_rigor":5,"rebuttal_strength":5,"risk_awareness":5},{"side":"B","evidence_quality":5,"logical_rigor":5,"rebuttal_strength":5,"risk_awareness":5}]}"""


def judge_user_prompt(evidence: EvidencePack, transcript: str) -> str:
    """Evidence pack plus the anonymized transcript."""
    return "\n\n".join(
        [
            f"Ticker: {evidence.ticker}",
            render_evidence(evidence),
            transcript,
            "Return a Verdict with one JudgeScore for Side A and one for Side B.",
        ]
    )


def opponent(side: Side) -> Side:
    """Return the other side of the debate."""
    if side == "bull":
        return "bear"
    return "bull"


def _turn_text(turn: AgentTurn | None, empty: str) -> str:
    if turn is None:
        return empty
    return _clip(turn.model_dump_json(), ITEM_CHAR_LIMIT * 2)


def _ranked_items(pack: EvidencePack) -> list[EvidenceItem]:
    """Metrics, then higher-scoring chunks, then risk highlights."""
    kind_order = {"metric": 0, "chunk": 1, "risk": 2}
    return sorted(
        pack.items,
        key=lambda item: (kind_order.get(item.kind, 9), -(item.score or 0.0), item.id),
    )


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _turn_shape(side: Side, round_name: RoundName) -> str:
    """Show the JSON object the analyst must return."""
    rebuttal = "[]" if round_name == "opening" else '["opponent claim you are answering"]'
    return (
        "Return only this JSON object. arguments is a list of objects, not a string. "
        f'{{"side":"{side}","round":"{round_name}","arguments":[{{"claim":"one sentence",'
        f'"evidence_ids":["E1"],"reasoning":"one sentence"}}],"rebuttal_to":{rebuttal}}}'
    )


def _round_instruction(round_name: RoundName) -> str:
    if round_name == "opening":
        return "Opening: state your strongest claims. rebuttal_to must be an empty list."
    if round_name == "rebuttal":
        return "Rebuttal: directly rebut the opponent's strongest point and put that claim in rebuttal_to."
    return (
        "Closing: directly rebut the opponent's strongest point, then admit one genuine weakness "
        "in your own case. Put the claim you answer in rebuttal_to."
    )
