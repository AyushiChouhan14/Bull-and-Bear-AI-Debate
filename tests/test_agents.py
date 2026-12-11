"""Tests for the LLM client, debate schemas, and the offline debate loop."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agents.debate import DebateError, run_debate
from src.agents.llm import LLMClient, LLMError, MockLLM, _await_groq_budget, _reset_groq_budget, parse_json_model
from src.agents.prompts import EVIDENCE_CHAR_BUDGET, render_evidence
from src.agents.schemas import AgentTurn, Argument, JudgeScore, Verdict
from src.config import ConfigError, LLMSettings, load_llm_settings
from src.rag.evidence import EvidenceItem, EvidencePack


def _argument() -> Argument:
    return Argument(
        claim="Revenue grew 50.0%.",
        evidence_ids=["E1"],
        reasoning="The evidence pack states the growth rate.",
    )


def _turn(side: str, round_name: str, claim: str, rebuttal: list[str] | None = None) -> AgentTurn:
    return AgentTurn(
        side=side,  # type: ignore[arg-type]
        round=round_name,  # type: ignore[arg-type]
        arguments=[
            Argument(
                claim=claim,
                evidence_ids=["E1"],
                reasoning="The cited evidence supports this claim.",
            )
        ],
        rebuttal_to=rebuttal or [],
    )


def _pack() -> EvidencePack:
    return EvidencePack(
        ticker="AAPL",
        items=[
            EvidenceItem(
                id="E1",
                kind="chunk",
                text="Revenue grew 50.0% to $180.",
                section="item_7",
            )
        ],
    )


def _client(transport: object) -> LLMClient:
    return LLMClient(LLMSettings(provider="ollama", ollama_model="llama3.1"), transport=transport)  # type: ignore[arg-type]


def test_fenced_json_validates_without_a_second_call() -> None:
    """A markdown fence still parses, and a valid reply is not sent back."""
    argument = _argument()
    calls: list[int] = []

    def transport(**kwargs: object) -> str:
        calls.append(1)
        return "```json\n" + argument.model_dump_json() + "\n```"

    parsed = _client(transport).generate("system", "describe growth", json_schema=Argument, temperature=0.1)
    assert parsed == argument
    assert calls == [1]


def test_invalid_json_is_reasked_once() -> None:
    """The first bad JSON is described in the follow-up prompt, and the second reply is kept."""
    argument = _argument()
    users: list[str] = []

    def transport(**kwargs: object) -> str:
        users.append(str(kwargs["user"]))
        if len(users) == 1:
            return "not json"
        return argument.model_dump_json()

    parsed = _client(transport).generate("system", "describe growth", json_schema=Argument)
    assert parsed == argument
    assert len(users) == 2
    assert "failed validation" in users[1]
    assert "not json" in users[1]


def test_two_invalid_json_replies_raise() -> None:
    """The client asks once, then stops."""
    calls: list[int] = []

    def transport(**kwargs: object) -> str:
        calls.append(1)
        return "still not json"

    with pytest.raises(LLMError, match="invalid JSON twice"):
        _client(transport).generate("system", "describe growth", json_schema=Argument)
    assert calls == [1, 1]


def test_daily_token_limit_is_not_retried() -> None:
    """A daily cap cannot succeed on a short retry. A per-minute cap still can."""
    from src.agents.llm import _is_retryable

    class RateLimitError(Exception):
        pass

    assert _is_retryable(RateLimitError("tokens per day")) is False
    assert _is_retryable(RateLimitError("tokens per minute")) is True


def test_timeout_is_retried_and_a_bad_request_is_not() -> None:
    """Timeouts get another attempt. A caller error does not."""
    timeouts: list[int] = []

    def flaky(**kwargs: object) -> str:
        timeouts.append(1)
        if len(timeouts) == 1:
            raise TimeoutError("slow")
        return "plain text"

    assert _client(flaky).generate("system", "hello", temperature=0.0) == "plain text"
    assert timeouts == [1, 1]

    rejected: list[int] = []

    def bad_request(**kwargs: object) -> str:
        rejected.append(1)
        raise ValueError("bad request")

    with pytest.raises(LLMError, match="request failed"):
        _client(bad_request).generate("system", "hello")
    assert rejected == [1]


def test_generate_dispatches_to_the_selected_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER groq calls the Groq completion function and no other provider."""
    seen: dict[str, object] = {}

    def fake(settings: LLMSettings, *, system: str, user: str, json_mode: bool, temperature: float) -> str:
        seen["provider"] = settings.provider
        seen["json_mode"] = json_mode
        seen["temperature"] = temperature
        seen["system"] = system
        return "ok"

    monkeypatch.setattr("src.agents.llm.complete_groq", fake)
    client = LLMClient(LLMSettings(provider="groq", groq_api_key="test-key"))
    assert client.generate("system", "hello", temperature=0.4) == "ok"
    assert seen == {
        "provider": "groq",
        "json_mode": False,
        "temperature": 0.4,
        "system": "system",
    }


def test_blank_api_key_is_replaced_from_the_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A blank key left in the process does not hide a key saved in the file."""
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=groq\nGROQ_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")

    settings = load_llm_settings(env_file)

    assert settings.groq_api_key == "from-file"


def test_nonempty_environment_key_wins_over_the_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A key already exported in the shell is left as it is."""
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "from-env")

    settings = load_llm_settings(env_file, provider="groq")

    assert settings.groq_api_key == "from-env"


def test_missing_provider_credentials_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each provider requires its own environment value."""
    missing = tmp_path / "missing.env"
    for name in ("LLM_PROVIDER", "GROQ_API_KEY", "GEMINI_API_KEY", "OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        load_llm_settings(missing)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        load_llm_settings(missing)
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        LLMClient(LLMSettings(provider="groq")).generate("system", "hello")

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_llm_settings(missing)

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")
    settings = load_llm_settings(missing)
    assert settings.provider == "ollama"
    assert settings.ollama_model == "llama3.1"


def test_argument_requires_an_evidence_id_and_verdict_covers_both_sides() -> None:
    """A claim cannot be stored without a citation, and the verdict needs sides A and B."""
    with pytest.raises(ValidationError):
        Argument(claim="Revenue grew.", evidence_ids=[], reasoning="No source.")
    score = JudgeScore(
        side="A",
        evidence_quality=8,
        logical_rigor=7,
        rebuttal_strength=6,
        risk_awareness=5,
    )
    with pytest.raises(ValidationError):
        Verdict(
            winner="A",
            confidence=0.6,
            rationale="Side A was more specific. Side B repeated one point. The gap was still clear.",
            scores=[score, score],
        )
    other = score.model_copy(update={"side": "B"})
    verdict = Verdict(
        winner="draw",
        confidence=0.4,
        rationale="The two cases were close. Both sides used the same filing. Neither argument was decisive.",
        scores=[score, other],
    )
    assert verdict.winner == "draw"


def test_debate_runs_three_rounds_and_passes_the_opponent_turn() -> None:
    """Bull and Bear each speak in opening, rebuttal, and closing, using the prior opponent turn."""
    script = [
        _turn("bull", "opening", "Demand is still expanding."),
        _turn("bear", "opening", "A lawsuit can reduce that demand."),
        _turn("bull", "rebuttal", "The lawsuit does not stop the expansion.", ["A lawsuit can reduce that demand."]),
        _turn("bear", "rebuttal", "The lawsuit is the stronger fact.", ["Demand is still expanding."]),
        _turn("bull", "closing", "Expansion remains the base case.", ["The lawsuit is the stronger fact."]),
        _turn("bear", "closing", "The lawsuit still dominates.", ["Expansion remains the base case."]),
    ]
    llm = MockLLM(script)
    turns = run_debate(_pack(), llm, temperature=0.3)

    assert [(turn.side, turn.round) for turn in turns] == [
        ("bull", "opening"),
        ("bear", "opening"),
        ("bull", "rebuttal"),
        ("bear", "rebuttal"),
        ("bull", "closing"),
        ("bear", "closing"),
    ]
    assert all(call.json_schema is AgentTurn and call.temperature == 0.3 for call in llm.calls)
    opening = llm.calls[0]
    assert "ONLY the evidence pack" in opening.system
    assert "evidence_ids" in opening.system
    assert "Be specific with numbers" in opening.system
    assert "strongest point" in opening.system
    assert "genuine weakness" in opening.system
    assert "[E1]" in opening.user
    assert "50.0%" in opening.user
    assert "None. You speak first." in opening.user
    assert "Demand is still expanding." in llm.calls[1].user
    assert "A lawsuit can reduce that demand." in llm.calls[2].user
    assert "genuine weakness" in llm.calls[4].user
    assert turns[5].rebuttal_to == ["Expansion remains the base case."]


def test_bare_claim_becomes_an_opening_turn() -> None:
    """A single claim is wrapped using the side and round already in the prompt."""
    raw = '{"claim":"Revenue grew.","evidence_ids":"E1","reasoning":"The filing says so."}'
    user = "Your side: bull\nRound: opening"

    turn = parse_json_model(raw, AgentTurn, user=user)

    assert turn.side == "bull"
    assert turn.round == "opening"
    assert turn.arguments[0].evidence_ids == ["E1"]
    assert turn.rebuttal_to == []


def test_rendered_evidence_stays_within_the_groq_budget() -> None:
    """A long filing pack is shortened, and the metric line is kept."""
    items = [
        EvidenceItem(id="M:revenue_growth_yoy", kind="metric", text="Revenue grew 50.0%.", side="metric"),
    ]
    items.extend(
        EvidenceItem(id=f"E{number}", kind="chunk", text="revenue " * 400, score=1.0, side="bull")
        for number in range(40)
    )
    text = render_evidence(EvidencePack(ticker="AAPL", items=items))

    assert "[M:revenue_growth_yoy]" in text
    assert "omitted" in text
    assert len(text) < EVIDENCE_CHAR_BUDGET + 80


def test_groq_budget_waits_before_exceeding_the_free_tier() -> None:
    """A second large request waits until the one-minute window has room."""
    _reset_groq_budget()
    clock = {"now": 0.0}
    slept: list[float] = []

    def now() -> float:
        return clock["now"]

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock["now"] += seconds

    _await_groq_budget(4000, now=now, sleep=sleep)
    _await_groq_budget(4000, now=now, sleep=sleep)

    assert slept
    assert slept[0] >= 60


def test_debate_rejects_plain_text() -> None:
    """A reply that is not an AgentTurn stops the loop."""

    class TextLLM:
        def generate(
            self,
            system: str,
            user: str,
            json_schema: type[object] | None = None,
            temperature: float = 0.2,
        ) -> str:
            return "not a turn"

    with pytest.raises(DebateError, match="AgentTurn"):
        run_debate(_pack(), TextLLM())
