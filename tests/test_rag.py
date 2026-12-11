"""Tests for chunking, normalized embeddings, FAISS search, and the evidence pack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics.ratios import MetricCard
from src.rag.chunker import CHUNK_WORDS, FilingSection, chunk_section, chunk_sections
from src.rag.embedder import QUERY_PREFIX, Embedder, l2_normalize
from src.rag.evidence import DEFAULT_QUERIES, build_evidence_pack, resolve_query
from src.rag.store import FaissStore, StoreError


def _section(text: str, section: str = "item_7") -> FilingSection:
    return FilingSection("aapl", "10-K", "2024-11-01", section, text)


def _vectors(texts: list[str]) -> np.ndarray:
    rows = []
    for text in texts:
        lowered = text.lower()
        if "growth" in lowered:
            rows.append([1.0, 0.0, 0.0])
        elif "risk" in lowered:
            rows.append([0.0, 1.0, 0.0])
        else:
            rows.append([0.0, 0.0, 1.0])
    return np.asarray(rows, dtype=np.float32)


def test_chunks_overlap_by_sixty_words_and_keep_metadata() -> None:
    """An 800-word section becomes 400-word windows that share 60 words."""
    words = [f"w{number}" for number in range(800)]
    chunks = chunk_section(_section(" ".join(words)))

    assert [chunk.chunk_id for chunk in chunks] == ["E1", "E2", "E3"]
    assert chunks[0].text.split() == words[0:CHUNK_WORDS]
    assert chunks[1].text.split() == words[340:740]
    assert chunks[2].text.split() == words[680:800]
    assert chunks[0].text.split()[-60:] == chunks[1].text.split()[:60]
    assert chunks[0].ticker == "AAPL"
    assert chunks[0].form == "10-K"
    assert chunks[0].filing_date == "2024-11-01"
    assert chunks[0].section == "item_7"


def test_chunk_ids_continue_across_sections() -> None:
    """The second section does not restart at E1."""
    first = _section(" ".join(f"a{number}" for number in range(10)), "item_1")
    second = _section(" ".join(f"b{number}" for number in range(10)), "item_1a")
    chunks = chunk_sections([first, second])
    assert [chunk.chunk_id for chunk in chunks] == ["E1", "E2"]
    assert chunks[1].section == "item_1a"


def test_embedder_batches_prefixes_queries_and_normalizes() -> None:
    """Queries receive the BGE prefix and every returned row has length 1."""
    calls: list[int] = []
    seen: list[str] = []

    def encoder(batch: list[str]) -> np.ndarray:
        calls.append(len(batch))
        seen.extend(batch)
        return np.full((len(batch), 4), 3.0, dtype=np.float32)

    embedder = Embedder(batch_size=2, encoder=encoder)
    vectors = embedder.encode(["alpha", "beta", "gamma"], is_query=False)
    query = embedder.encode(["growth"], is_query=True)

    assert calls == [2, 1, 1]
    assert vectors.shape == (3, 4)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert seen[-1] == f"{QUERY_PREFIX}growth"
    assert query.shape == (1, 4)
    assert l2_normalize(np.zeros((1, 3), dtype=np.float32)).tolist() == [[0.0, 0.0, 0.0]]


def test_store_search_filter_and_reload(tmp_path: Path) -> None:
    """Build persists an index, section filters apply, and a new store can search it."""
    embedder = Embedder(encoder=_vectors)
    store = FaissStore("aapl", cache_dir=tmp_path, embedder=embedder)
    chunks = chunk_sections(
        [
            _section("revenue growth and expanding demand", "item_7"),
            _section("litigation risk from an ongoing lawsuit", "item_1a"),
            _section("unrelated boilerplate about offices", "item_1"),
        ]
    )
    store.build(chunks)

    growth = store.search("growth", k=1)
    risks = store.search("risks", k=1, section_filter="ITEM_1A")
    reloaded = FaissStore("AAPL", cache_dir=tmp_path, embedder=embedder)
    again = reloaded.search("growth", k=1, section_filter="item_7")

    assert growth[0].chunk.chunk_id == "E1"
    assert growth[0].score == pytest.approx(1.0)
    assert risks[0].chunk.section == "item_1a"
    assert risks[0].chunk.chunk_id == "E2"
    assert again[0].chunk.chunk_id == "E1"
    assert (tmp_path / "AAPL" / "index.faiss").is_file()


def test_evidence_pack_merges_chunks_metrics_and_risk_highlights(tmp_path: Path) -> None:
    """Every pack item has a unique id, including metric and risk citations."""
    embedder = Embedder(encoder=_vectors)
    store = FaissStore("msft", cache_dir=tmp_path, embedder=embedder)
    store.build(
        chunk_sections(
            [
                _section("revenue growth and expanding demand", "item_7"),
                _section("litigation risk from an ongoing lawsuit", "item_1a"),
            ]
        )
    )
    drift = pd.DataFrame(
        [
            {
                "label": "NEW",
                "similarity": 0.1,
                "text": "A supplier concentration risk appeared for the first time.",
                "side": "current",
            },
            {
                "label": "UNCHANGED",
                "similarity": 0.99,
                "text": "Weather can still delay shipments in the winter quarter.",
                "side": "current",
            },
        ]
    )
    cards = {
        "revenue_growth_yoy": MetricCard(0.5, "FY2024", "Revenue grew 50.0% from FY2023 to FY2024."),
        "gross_margin": MetricCard(None, "", "Gross margin is unavailable because gross profit was missing."),
    }

    pack = build_evidence_pack(
        "msft",
        {"bull": ["growth"], "bear": ["growth", "risks"]},
        k=1,
        metric_cards=cards,
        risk_drift=drift,
        store=store,
    )

    ids = [item.id for item in pack.items]
    assert ids == ["E1", "E2", "M:revenue_growth_yoy", "R1"]
    assert len(ids) == len(set(ids))
    by_id = {item.id: item for item in pack.items}
    assert by_id["E1"].side == "both"
    assert by_id["E1"].kind == "chunk"
    assert by_id["E2"].side == "bear"
    assert by_id["M:revenue_growth_yoy"].text == "Revenue grew 50.0% from FY2023 to FY2024."
    assert by_id["R1"].kind == "risk"
    assert by_id["R1"].text.startswith("NEW (0.10):")
    assert pack.ticker == "MSFT"


def test_empty_index_build_is_rejected(tmp_path: Path) -> None:
    """A ticker with no chunks does not write an index."""
    store = FaissStore("nvda", cache_dir=tmp_path, embedder=Embedder(encoder=_vectors))
    with pytest.raises(StoreError, match="no chunks"):
        store.build([])


def test_search_before_build_names_the_cache_path(tmp_path: Path) -> None:
    """Searching a ticker with no saved index explains where the index should be."""
    store = FaissStore("ibm", cache_dir=tmp_path, embedder=Embedder(encoder=_vectors))
    with pytest.raises(StoreError, match="IBM"):
        store.search("growth", k=1)


def test_named_themes_expand_and_other_queries_stay_literal() -> None:
    """Bull and bear theme names become retrieval phrases."""
    assert tuple(DEFAULT_QUERIES["bull"]) == (
        "growth",
        "moat",
        "margins",
        "cash flow",
        "guidance",
    )
    assert tuple(DEFAULT_QUERIES["bear"]) == (
        "risks",
        "litigation",
        "debt",
        "competition",
        "margin pressure",
        "customer concentration",
    )
    assert resolve_query("Litigation").startswith("litigation")
    assert resolve_query("custom question about buybacks") == "custom question about buybacks"
