"""Environment variables and application settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
SEC_MAX_RPS = 10.0


class ConfigError(RuntimeError):
    """Raised when a required environment setting is missing."""


class Settings(BaseModel):
    """Runtime settings loaded from the environment."""

    model_config = ConfigDict(frozen=True)

    sec_user_agent: str
    cache_dir: Path = Field(default=CACHE_DIR)
    sec_max_rps: float = SEC_MAX_RPS


class LLMSettings(BaseModel):
    """Provider selection and credentials for the debate models."""

    model_config = ConfigDict(frozen=True)

    provider: Literal["groq", "gemini", "ollama"]
    groq_api_key: str = ""
    gemini_api_key: str = ""
    ollama_model: str = ""
    timeout_seconds: float = 60.0


def _load_env_file(path: Path) -> None:
    """Fill missing or blank environment variables from a dotenv file.

    A non-empty variable already in the process still wins. A blank one is
    replaced, so saving .env after an earlier failed run takes effect.
    """
    if not path.is_file():
        return
    for key, value in dotenv_values(path).items():
        if not key or value is None:
            continue
        if os.environ.get(key, "").strip():
            continue
        os.environ[key] = value


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from the environment and an optional .env file.

    Existing non-empty environment variables win over the file. SEC requests
    require SEC_USER_AGENT so EDGAR can identify the caller.
    """
    path = PROJECT_ROOT / ".env" if env_file is None else env_file
    _load_env_file(path)
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise ConfigError(
            "SEC_USER_AGENT is not set. Copy .env.example to .env and set your name and email."
        )
    return Settings(sec_user_agent=user_agent)


def load_llm_settings(env_file: Path | None = None, *, provider: str | None = None) -> LLMSettings:
    """Load the key or model for the selected provider.

    Pass provider to use the sidebar choice. Otherwise LLM_PROVIDER is read
    from the environment. Does not require SEC_USER_AGENT. GROQ_API_KEY,
    GEMINI_API_KEY, and OLLAMA_MODEL are required only for the selected provider.
    """
    path = PROJECT_ROOT / ".env" if env_file is None else env_file
    _load_env_file(path)
    selected = os.environ.get("LLM_PROVIDER", "") if provider is None else provider
    provider_name = _parse_provider(selected.strip().lower())
    settings = LLMSettings(
        provider=provider_name,
        groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
        ollama_model=os.environ.get("OLLAMA_MODEL", "").strip(),
    )
    if settings.provider == "groq" and not settings.groq_api_key:
        raise ConfigError("GROQ_API_KEY is not set.")
    if settings.provider == "gemini" and not settings.gemini_api_key:
        raise ConfigError("GEMINI_API_KEY is not set.")
    if settings.provider == "ollama" and not settings.ollama_model:
        raise ConfigError("OLLAMA_MODEL is not set.")
    return settings


def _parse_provider(value: str) -> Literal["groq", "gemini", "ollama"]:
    """Return the provider name, or raise when the environment is unset or unknown."""
    if value == "groq":
        return "groq"
    if value == "gemini":
        return "gemini"
    if value == "ollama":
        return "ollama"
    raise ConfigError("LLM_PROVIDER must be groq, gemini, or ollama.")
