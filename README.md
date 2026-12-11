# Bull vs Bear AI Debate

> Two AI agents argue for and against a stock using its real SEC filings. A third AI judges who won, and a verifier checks every claim against the source.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** <your-streamlit-link>  |  **Demo video:** <link>

> Educational project. Not financial advice.

## Why this project

LLMs confidently hallucinate financial claims. This project forces AI agents to debate using only evidence retrieved from SEC EDGAR filings and computed financial metrics, then measures how grounded and unbiased the debate actually was.

## Features

- **SEC EDGAR ingestion:** 10-K/10-Q filings and XBRL financial facts, with caching and rate limiting
- **Financial analytics:** growth, margins, free cash flow, leverage, ROE, anomaly flags
- **Risk Drift Detector:** highlights newly added, changed and removed risk factors year over year
- **Finance-aware sentiment:** Loughran-McDonald tone shift in MD&A
- **RAG pipeline:** section-aware chunking, local embeddings, FAISS retrieval
- **Multi-agent debate:** Bull, Bear and Judge with typed (Pydantic) outputs
- **Citation Verifier:** every claim is checked against its cited evidence, producing a Grounding Score
- **Evaluation:** judge position-bias test and a 20-ticker mini backtest

## Screenshots

| Debate | Dashboard | Risk Drift |
|---|---|---|
| ![](docs/debate.png) | ![](docs/dashboard.png) | ![](docs/risk.png) |

## Architecture

```text
                    ┌──────────────────────────────┐
                    │        Streamlit UI          │
                    │ Debate | Dashboard | Filing  │
                    │ Insights | Evaluation        │
                    └──────────────┬───────────────┘
                                   │ ticker
                    ┌──────────────▼───────────────┐
                    │        Orchestrator          │
                    │   (debate loop, caching)     │
                    └───┬─────────┬─────────┬──────┘
                        │         │         │
        ┌───────────────▼──┐  ┌───▼────────┐ │
        │  DATA LAYER      │  │ ANALYTICS  │ │
        │ SEC EDGAR client │  │ ratios.py  │ │
        │ - submissions    │─▶│ trends     │ │
        │ - companyfacts   │  │ risk_drift │ │
        │ - 10-K/10-Q HTML │  │ sentiment  │ │
        │ yfinance prices  │  └─────┬──────┘ │
        └────────┬─────────┘        │        │
                 │ cleaned text     │ metrics│
        ┌────────▼─────────┐        │        │
        │ RAG LAYER        │        │        │
        │ section parser   │        │        │
        │ chunker          │        │        │
        │ embeddings       │        │        │
        │ vector store     │        │        │
        └────────┬─────────┘        │        │
                 │ top-k chunks     │        │
            ┌────▼──────────────────▼────────▼───┐
            │ EVIDENCE PACK (chunk IDs + metrics) │
            └────┬───────────────┬───────────────┘
                 │               │
          ┌──────▼─────┐   ┌─────▼──────┐
          │ Bull Agent │◀─▶│ Bear Agent │   (3 rounds)
          └──────┬─────┘   └─────┬──────┘
                 └───────┬───────┘
                  ┌──────▼───────┐
                  │ Judge Agent  │ rubric JSON
                  └──────┬───────┘
                  ┌──────▼───────────┐
                  │ Citation Verifier │ grounding score
                  └──────┬───────────┘
                  ┌──────▼───────────┐
                  │ Eval + Backtest  │
                  └──────────────────┘
```

Data flow in one sentence: ticker → CIK → filings and XBRL facts → clean + chunk + embed → analytics produce metrics → evidence pack → Bull and Bear argue 3 rounds using only the pack → Judge scores → Verifier checks citations → UI shows everything.

## Tech stack

Python, Streamlit, pandas, Plotly, scikit-learn, sentence-transformers, FAISS, Pydantic, yfinance, Groq/Gemini/Ollama, pytest, Docker

## Quickstart

```bash
git clone https://github.com/<you>/bull-vs-bear-ai && cd bull-vs-bear-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add SEC_USER_AGENT="Your Name your@email.com" and an LLM key
streamlit run app/main.py
```

The same steps are `make setup` and `make run`. Tests and the basic mypy check are `make test`.

Docker:

```bash
docker build -t bull-vs-bear .
docker run --rm -p 8501:8501 --env-file .env bull-vs-bear
```

SEC requests send `SEC_USER_AGENT`, stay at or below 10 requests per second, and cache responses under `data/cache`. LLM calls go through `src/agents/llm.py` (`groq`, `gemini`, or `ollama`).

## How it works

1. Resolve ticker to CIK, pull latest filings and XBRL facts
2. Parse 10-K into sections, chunk, embed, index
3. Compute metrics, risk drift and sentiment
4. Build an Evidence Pack where every item has an ID
5. Bull and Bear debate for 3 rounds, citing evidence IDs
6. Judge scores both on a rubric; Verifier computes Grounding Scores

## Evaluation results

These cells stay blank until you measure them. Do not fill them with guessed numbers.

| Test | Result |
|---|---|
| Avg Grounding Score (Bull / Bear) | Not measured yet |
| Judge position-bias agreement (swap test) | Not measured yet |
| Bull-verdict vs Bear-verdict 90-day return (n=20) | Not measured yet |

```bash
python -m src.eval.position_bias   # writes data/position_bias.csv
python -m src.eval.backtest        # writes data/results.csv
```

`notebooks/backtest_analysis.ipynb` charts the backtest. Limitations: small sample, not predictive evidence, LLM-as-judge subjectivity. The 90-day return also ignores transaction costs, and company facts downloaded on the run date can include periods filed after the 10-K.

## Design decisions

- Evidence IDs and a verifier reduce hallucination
- Provider-agnostic LLM layer to stay on free tiers
- Sides anonymized and order randomized for the Judge to limit bias

## Roadmap

Peer comparison, earnings-call transcripts, FinBERT, multi-ticker comparison

## License

MIT
