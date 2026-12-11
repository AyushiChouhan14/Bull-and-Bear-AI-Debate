"""User-facing messages for the Streamlit research flow."""

from __future__ import annotations

import logging

from src.agents.debate import DebateError
from src.agents.judge import JudgeError
from src.agents.llm import LLMError
from src.config import ConfigError
from src.data.prices import PriceError
from src.data.sec_client import SecError
from src.rag.store import StoreError

logger = logging.getLogger(__name__)


class ResearchError(RuntimeError):
    """Raised when the research pipeline cannot continue."""


def friendly_message(exc: Exception) -> str:
    """Turn a pipeline failure into a short message for the page."""
    if isinstance(exc, ResearchError):
        logger.warning("Research stopped: %s", exc)
        return str(exc)
    if isinstance(exc, ConfigError):
        logger.warning("Research stopped: %s", exc)
        return str(exc)
    if isinstance(exc, SecError):
        logger.warning("Research stopped: %s", exc, exc_info=exc)
        text = str(exc)
        if "No CIK" in text or "Ticker is empty" in text:
            return f"{text} Check the symbol and try again."
        if "failed" in text.lower():
            return (
                "SEC EDGAR could not return the filings. "
                "Check your connection and SEC_USER_AGENT, then try again."
            )
        return text
    if isinstance(exc, PriceError):
        logger.warning("Research stopped: %s", exc)
        return str(exc)
    if isinstance(exc, (LLMError, DebateError, JudgeError)):
        logger.warning("Research stopped: %s", exc, exc_info=exc)
        text = str(exc)
        if text.endswith("request failed."):
            return "The debate model could not finish a reply. Check the provider key and try again."
        return text
    if isinstance(exc, StoreError):
        logger.warning("Research stopped: %s", exc, exc_info=exc)
        return "The filing index could not be built. Try the ticker again."
    logger.exception("Unexpected research failure")
    return "Something went wrong while running the analysis. Check the ticker and try again."
