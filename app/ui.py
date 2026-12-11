"""Sidebar, pipeline status, and the shared page chrome."""

from __future__ import annotations

import os

import streamlit as st

from app.cache import cached_analyze, cached_embed, cached_fetch, cached_parse, shared_embedder
from app.errors import friendly_message
from app.research import ResearchResult, run_research
from src.logging_config import configure_logging

STYLE = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
.footer-note { color: #5c6770; font-size: 0.9rem; }
div[data-testid="stMetric"] { background: #f7f8fa; padding: 0.6rem 0.8rem; border-radius: 8px; }
</style>
"""

PROVIDERS = ("groq", "gemini", "ollama")
PROVIDER_LABELS = {"groq": "Groq", "gemini": "Gemini", "ollama": "Ollama"}


def boot(title: str) -> ResearchResult | None:
    """Draw the sidebar, run the pipeline when asked, and return the latest result."""
    configure_logging()
    st.set_page_config(page_title=f"{title} · Bull vs Bear", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    ticker, provider, rounds, clicked = render_sidebar()
    if clicked:
        _execute(ticker, provider, rounds)
    result = st.session_state.get("research")
    if isinstance(result, ResearchResult):
        return result
    return None


def render_sidebar() -> tuple[str, str, int, bool]:
    """Ticker, provider, round count, and the Run button."""
    with st.sidebar:
        st.header("Research")
        ticker = st.text_input("Ticker", key="ticker", placeholder="AAPL")
        current = os.environ.get("LLM_PROVIDER", "groq").strip().lower()
        index = PROVIDERS.index(current) if current in PROVIDERS else 0
        provider = st.selectbox(
            "LLM provider",
            PROVIDERS,
            index=index,
            format_func=lambda name: PROVIDER_LABELS[name],
            key="llm_provider",
        )
        rounds = st.slider("Rounds", min_value=1, max_value=3, value=3, key="rounds")
        st.caption("1 opening, 2 adds the rebuttal, 3 adds the closing.")
        clicked = st.button("Run", type="primary", use_container_width=True)
    return ticker, str(provider), int(rounds), bool(clicked)


def render_footer() -> None:
    """Educational disclaimer shown at the bottom of every page."""
    st.divider()
    st.markdown(
        '<p class="footer-note">Educational project only. This is not financial advice.</p>',
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    """Prompt shown before the first successful run."""
    st.info("Enter a ticker in the sidebar and press Run.")


def _execute(ticker: str, provider: str, rounds: int) -> None:
    message = ""
    with st.status("Starting", expanded=True) as status:
        def on_step(name: str) -> None:
            status.update(label=name)
            status.write(name)

        try:
            result = run_research(
                ticker,
                provider=provider,
                rounds=rounds,
                embedder_fn=shared_embedder,
                on_step=on_step,
                fetch_fn=cached_fetch,
                parse_fn=cached_parse,
                embed_fn=cached_embed,
                analyze_fn=cached_analyze,
            )
        except Exception as exc:
            status.update(label="Research stopped", state="error")
            message = friendly_message(exc)
            result = None
        else:
            status.update(label="Research complete", state="complete")
    if message:
        st.error(message)
        return
    st.session_state["research"] = result
