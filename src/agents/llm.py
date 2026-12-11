"""Provider-agnostic LLM client for Groq, Gemini, and Ollama."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast, overload

from pydantic import BaseModel, ValidationError
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import ConfigError, LLMSettings, load_llm_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-2.0-flash"
# Free-tier Groq allows 8,000 tokens per minute. Reserve output and stay under it.
GROQ_MAX_OUTPUT_TOKENS = 1200
GROQ_TPM_BUDGET = 7000
RETRY_ATTEMPTS = 3
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
RETRY_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "DeadlineExceeded",
    "InternalServerError",
    "PoolTimeout",
    "RateLimitError",
    "ReadTimeout",
    "ResourceExhausted",
    "ServiceUnavailable",
    "TimeoutException",
    "TooManyRequests",
    "WriteTimeout",
}
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when a model request or its JSON cannot be used."""


class Transport(Protocol):
    """Callable used in tests in place of a provider HTTP call."""

    def __call__(self, *, system: str, user: str, json_mode: bool, temperature: float) -> str:
        """Return the raw model text."""
        ...


@dataclass(frozen=True)
class LLMCall:
    """One prompt a MockLLM was asked to answer."""

    system: str
    user: str
    json_schema: type[BaseModel] | None
    temperature: float


class LLMClient:
    """Call Groq, Gemini, or Ollama and optionally validate JSON with Pydantic.

    LLM_PROVIDER selects the backend. Pass transport in tests to skip the network.
    A response that does not match json_schema is sent back to the model once.
    """

    def __init__(self, settings: LLMSettings | None = None, *, transport: Transport | None = None) -> None:
        """Load provider settings unless the caller already built them."""
        self.settings = settings if settings is not None else load_llm_settings()
        self._transport = transport

    @overload
    def generate(
        self,
        system: str,
        user: str,
        json_schema: None = None,
        temperature: float = 0.2,
    ) -> str: ...

    @overload
    def generate(
        self,
        system: str,
        user: str,
        json_schema: type[T],
        temperature: float = 0.2,
    ) -> T: ...

    def generate(
        self,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str | BaseModel:
        """Generate text, or a validated model when json_schema is a Pydantic class."""
        raw = self._complete(system, user, json_mode=json_schema is not None, temperature=temperature)
        if json_schema is None:
            return raw
        try:
            return parse_json_model(raw, json_schema, user=user)
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("LLM JSON failed validation; asking once more: %s", exc)
            repaired = _repair_prompt(user, raw, exc)
            second = self._complete(system, repaired, json_mode=True, temperature=temperature)
            try:
                return parse_json_model(second, json_schema, user=user)
            except (json.JSONDecodeError, ValidationError) as second_exc:
                raise LLMError("The model returned invalid JSON twice.") from second_exc

    def _complete(self, system: str, user: str, *, json_mode: bool, temperature: float) -> str:
        prompt = _with_json_hint(system, user, json_mode)

        def operation() -> str:
            if self._transport is not None:
                return self._transport(system=system, user=prompt, json_mode=json_mode, temperature=temperature)
            return _dispatch(
                self.settings,
                system=system,
                user=prompt,
                json_mode=json_mode,
                temperature=temperature,
            )

        try:
            return _call_with_retry(operation)
        except (LLMError, ConfigError):
            raise
        except Exception as exc:
            if _is_daily_token_limit(exc):
                # #region agent log
                _agent_dbg("daily token limit surfaced", {"error": type(exc).__name__}, "F")
                # #endregion
                logger.warning("%s daily token limit reached: %s", self.settings.provider, exc)
                raise LLMError(
                    "Groq's free daily token limit is used up. Wait a few minutes and press Run again."
                ) from exc
            logger.warning("%s request failed: %s", self.settings.provider, exc)
            raise LLMError(f"{self.settings.provider} request failed.") from exc


class MockLLM:
    """Replay scripted Pydantic objects so the debate loop runs without a provider."""

    def __init__(self, outputs: Sequence[BaseModel]) -> None:
        """Copy the script. Each generate call consumes the next object."""
        self._outputs = list(outputs)
        self.calls: list[LLMCall] = []

    @overload
    def generate(
        self,
        system: str,
        user: str,
        json_schema: None = None,
        temperature: float = 0.2,
    ) -> str: ...

    @overload
    def generate(
        self,
        system: str,
        user: str,
        json_schema: type[T],
        temperature: float = 0.2,
    ) -> T: ...

    def generate(
        self,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str | BaseModel:
        """Return the next scripted object, validated against json_schema when one is given."""
        self.calls.append(LLMCall(system, user, json_schema, temperature))
        if not self._outputs:
            raise LLMError("MockLLM has no scripted replies left.")
        item = self._outputs.pop(0)
        if json_schema is None:
            return item.model_dump_json()
        return json_schema.model_validate(item.model_dump())


def parse_json_model(raw: str, schema: type[T], *, user: str = "") -> T:
    """Parse model text, including a markdown fence, into a Pydantic model."""
    text = _FENCE.sub("", raw.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(text[start : end + 1])
    if isinstance(data, dict):
        data = _coerce_payload(data, schema, user)
    return schema.model_validate(data)


def complete_groq(
    settings: LLMSettings,
    *,
    system: str,
    user: str,
    json_mode: bool,
    temperature: float,
) -> str:
    """Chat completion on Groq. JSON mode requests a JSON object."""
    if not settings.groq_api_key:
        raise ConfigError("GROQ_API_KEY is not set.")
    from groq import Groq

    client = Groq(api_key=settings.groq_api_key, timeout=settings.timeout_seconds, max_retries=0)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        return _groq_completion(
            client,
            messages,
            model=GROQ_MODEL,
            json_mode=json_mode,
            temperature=temperature,
            timeout=settings.timeout_seconds,
        )
    except Exception as exc:
        if not _is_daily_token_limit(exc):
            raise
        # #region agent log
        _agent_dbg("daily limit on primary model", {"model": GROQ_MODEL, "fallback": GROQ_FALLBACK_MODEL}, "F")
        # #endregion
        logger.warning("Daily token limit reached for %s. Calling %s.", GROQ_MODEL, GROQ_FALLBACK_MODEL)
        return _groq_completion(
            client,
            messages,
            model=GROQ_FALLBACK_MODEL,
            json_mode=json_mode,
            temperature=temperature,
            timeout=settings.timeout_seconds,
        )


def complete_gemini(
    settings: LLMSettings,
    *,
    system: str,
    user: str,
    json_mode: bool,
    temperature: float,
) -> str:
    """Chat completion on Gemini. JSON mode sets the response mime type."""
    if not settings.gemini_api_key:
        raise ConfigError("GEMINI_API_KEY is not set.")
    import google.generativeai as genai

    genai.configure(api_key=settings.gemini_api_key)
    generation_config: dict[str, object] = {"temperature": temperature}
    if json_mode:
        generation_config["response_mime_type"] = "application/json"
    model = genai.GenerativeModel(
        GEMINI_MODEL,
        system_instruction=system,
        generation_config=cast(Any, generation_config),
    )
    response = model.generate_content(user, request_options={"timeout": settings.timeout_seconds})
    text = getattr(response, "text", None)
    if not text:
        raise LLMError("Gemini returned an empty response.")
    return str(text)


def complete_ollama(
    settings: LLMSettings,
    *,
    system: str,
    user: str,
    json_mode: bool,
    temperature: float,
) -> str:
    """Chat completion on a local Ollama model."""
    if not settings.ollama_model:
        raise ConfigError("OLLAMA_MODEL is not set.")
    from ollama import Client

    client = Client(timeout=settings.timeout_seconds)
    response = client.chat(
        model=settings.ollama_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        format="json" if json_mode else None,
        options={"temperature": temperature},
    )
    content = response.message.content
    if not content:
        raise LLMError("Ollama returned an empty response.")
    return content


def _dispatch(
    settings: LLMSettings,
    *,
    system: str,
    user: str,
    json_mode: bool,
    temperature: float,
) -> str:
    providers = {
        "groq": complete_groq,
        "gemini": complete_gemini,
        "ollama": complete_ollama,
    }
    logger.info("Calling %s", settings.provider)
    return providers[settings.provider](
        settings,
        system=system,
        user=user,
        json_mode=json_mode,
        temperature=temperature,
    )


_groq_window: deque[tuple[float, int]] = deque()
_groq_lock = threading.Lock()


def _groq_completion(
    client: Any,
    messages: list[dict[str, str]],
    *,
    model: str,
    json_mode: bool,
    temperature: float,
    timeout: float,
) -> str:
    """One Groq chat completion. The caller chooses the model id."""
    reserved = _estimate_tokens(messages[0]["content"], messages[1]["content"], GROQ_MAX_OUTPUT_TOKENS)
    _await_groq_budget(reserved)
    request: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "timeout": timeout,
        "max_completion_tokens": GROQ_MAX_OUTPUT_TOKENS,
        "reasoning_effort": "low",
    }
    if json_mode:
        request["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**request)  # type: ignore[call-overload]
    usage = getattr(response, "usage", None)
    actual = getattr(usage, "total_tokens", None)
    if isinstance(actual, int):
        _replace_last_groq_usage(actual)
    content = response.choices[0].message.content if response.choices else None
    if not content:
        raise LLMError("Groq returned an empty response.")
    # #region agent log
    _agent_dbg("groq completion ok", {"model": model, "chars": len(content)}, "G")
    # #endregion
    return content


def _is_daily_token_limit(exc: BaseException) -> bool:
    """True when Groq rejected the call for the free daily token cap."""
    return "tokens per day" in str(exc)


def _agent_dbg(message: str, data: dict[str, object], hypothesis_id: str) -> None:
    # #region agent log
    try:
        import json
        import time

        payload = {
            "sessionId": "053e82",
            "timestamp": int(time.time() * 1000),
            "location": "src/agents/llm.py",
            "message": message,
            "data": data,
            "hypothesisId": hypothesis_id,
            "runId": "post-fix",
        }
        with open("/Users/ayush/Desktop/Bull vs Bear AI Debate/.cursor/debug-053e82.log", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
    except Exception:
        pass
    # #endregion


def _estimate_tokens(system: str, user: str, max_output: int) -> int:
    """Rough token count from characters, plus the reserved reply."""
    return (len(system) + len(user)) // 4 + max_output


def _reset_groq_budget() -> None:
    """Clear the local token window. Tests use this."""
    with _groq_lock:
        _groq_window.clear()


def _await_groq_budget(
    tokens: int,
    *,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until this request fits the free-tier tokens-per-minute budget."""
    needed = min(tokens, GROQ_TPM_BUDGET)
    with _groq_lock:
        while True:
            current = now()
            while _groq_window and current - _groq_window[0][0] >= 60:
                _groq_window.popleft()
            used = sum(count for _, count in _groq_window)
            if used + needed <= GROQ_TPM_BUDGET or not _groq_window:
                _groq_window.append((current, needed))
                return
            wait = 60 - (current - _groq_window[0][0]) + 0.2
            logger.info("Waiting %.0f seconds for the Groq token limit.", wait)
            sleep(wait)


def _replace_last_groq_usage(actual: int) -> None:
    """Replace the reserved token count with the provider's measured total."""
    with _groq_lock:
        if not _groq_window:
            return
        stamp, _ = _groq_window[-1]
        _groq_window[-1] = (stamp, min(actual, GROQ_TPM_BUDGET))


def _call_with_retry(operation: Callable[[], str]) -> str:
    """Run a provider call, retrying timeouts and transient HTTP statuses."""

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
        stop=stop_after_attempt(RETRY_ATTEMPTS),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def attempt() -> str:
        return operation()

    return attempt()


def _is_retryable(exc: BaseException) -> bool:
    if _is_daily_token_limit(exc):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__ in RETRY_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status in RETRY_STATUS:
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) in RETRY_STATUS


def _with_json_hint(system: str, user: str, json_mode: bool) -> str:
    if json_mode and "json" not in f"{system}\n{user}".lower():
        return user + "\n\nReply with one JSON object."
    return user


def _coerce_payload(data: dict[str, Any], schema: type[BaseModel], user: str) -> dict[str, Any]:
    """Fill the debate fields the model left out when it returned one claim."""
    from src.agents.schemas import AgentTurn

    if schema is not AgentTurn:
        return data
    payload = dict(data)
    arguments = payload.get("arguments")
    bare_claim = arguments is None and "claim" in payload and "evidence_ids" in payload
    if bare_claim:
        arguments = {
            "claim": payload.get("claim"),
            "evidence_ids": payload.get("evidence_ids"),
            "reasoning": payload.get("reasoning", payload.get("claim")),
        }
    if isinstance(arguments, dict):
        arguments = [arguments]
    if isinstance(arguments, list):
        payload["arguments"] = [
            _coerce_argument(item) if isinstance(item, dict) else item for item in arguments
        ]
    if not payload.get("side"):
        payload["side"] = _labeled_value(user, "Your side:")
    if not payload.get("round"):
        payload["round"] = _labeled_value(user, "Round:")
    if payload.get("round") == "opening":
        payload["rebuttal_to"] = []
    elif bare_claim and not payload.get("rebuttal_to"):
        payload["rebuttal_to"] = ["opponent claim"]
    return payload


def _coerce_argument(item: dict[str, Any]) -> dict[str, Any]:
    argument = dict(item)
    evidence_ids = argument.get("evidence_ids")
    if isinstance(evidence_ids, str) and evidence_ids.strip():
        argument["evidence_ids"] = [evidence_ids.strip()]
    return argument


def _labeled_value(user: str, label: str) -> str:
    for line in user.splitlines():
        if line.startswith(label):
            return line[len(label) :].strip()
    return ""


def _repair_prompt(user: str, raw: str, error: BaseException) -> str:
    clipped = raw.strip()
    if len(clipped) > 4000:
        clipped = clipped[:4000]
    return (
        f"{user}\n\nYour previous reply failed validation:\n{error}\n"
        f"Previous reply:\n{clipped}\n"
        "Reply again with only one JSON object that matches the schema."
    )
