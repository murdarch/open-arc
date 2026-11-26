"""Unit tests for open-arc core primitives, synthetic fixture DB, router, and AST guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from open_arc.builder import validate_generated_python
from open_arc.fixture_db import build_synthetic_financial_db, make_sql_tool
from open_arc.llm import ModelEndpoint, OpenAICompatClient
from open_arc.primitives import (
    ARCContext,
    PreconditionFailed,
    check_precondition,
    convert,
    do,
    extract,
    invoke_tool,
    lm,
    load,
    narrate,
)
from open_arc.router import ARCRouter, EmbeddingBackend, cosine_similarity


class ToyEmbedder(EmbeddingBackend):
    """Deterministic bag-of-keywords embedder for offline unit tests."""

    VOCAB = ("kstl", "aeth", "fy2025", "cy2025", "revenue", "growth", "price", "split")

    def embed_many(self, texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.array([1.0 if tok in low else 0.0 for tok in self.VOCAB], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            rows.append(vec)
        return np.vstack(rows)


def make_mock_client(responses: list[str]) -> OpenAICompatClient:
    queue = list(responses)

    def transport(_payload: dict[str, Any]) -> dict[str, Any]:
        content = queue.pop(0)
        return {
            "model": "mock-slm",
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }

    return OpenAICompatClient(ModelEndpoint("http://mock", "mock-slm"), transport=transport)


def test_fixture_db_invariants() -> None:
    conn = build_synthetic_financial_db()
    sql = make_sql_tool(conn)

    # KSTL FY2025 vs CY2025 divergence
    fy_rows = sql(
        "SELECT fiscal_year, SUM(revenue_musd) AS rev FROM quarterly_financials "
        "WHERE ticker = ? AND fiscal_year IN (2024, 2025) GROUP BY fiscal_year ORDER BY fiscal_year",
        ["KSTL"],
    )
    assert fy_rows == [{"fiscal_year": 2024, "rev": 1000.0}, {"fiscal_year": 2025, "rev": 1200.0}]

    cy_rows = sql(
        "SELECT calendar_year, SUM(revenue_musd) AS rev FROM quarterly_financials "
        "WHERE ticker = ? AND calendar_year IN (2024, 2025) GROUP BY calendar_year ORDER BY calendar_year",
        ["KSTL"],
    )
    assert cy_rows == [{"calendar_year": 2024, "rev": 1120.0}, {"calendar_year": 2025, "rev": 1500.0}]

    # AETH split-adjusted vs raw divergence
    px = sql("SELECT trade_date, raw_close, adj_close FROM daily_prices WHERE ticker = 'AETH' ORDER BY trade_date")
    raw_ret = (px[1]["raw_close"] / px[0]["raw_close"] - 1.0) * 100.0
    adj_ret = (px[1]["adj_close"] / px[0]["adj_close"] - 1.0) * 100.0
    assert round(raw_ret, 2) == -66.25
    assert round(adj_ret, 2) == 35.00

    # Read-only enforcement
    with pytest.raises(ValueError, match="Only read-only"):
        sql("DELETE FROM companies")


def test_seven_primitives_and_precondition_guard() -> None:
    embedder = ToyEmbedder()
    client = make_mock_client(
        [
            '{"value": "KSTL"}',
            '{"value": "2025"}',
            '{"value": "calendar"}',
            "ok-micro-step",
        ]
    )
    conn = build_synthetic_financial_db()
    ctx = ARCContext(
        extractor_client=client,
        tools={"sql_query": make_sql_tool(conn)},
        embed_fn=embedder.embed_one,
        similarity_fn=cosine_similarity,
    )

    # store + load (exact + vector)
    ctx.store("target_company", "KSTL", description="KSTL revenue target")
    assert load(ctx, "target_company", str) == "KSTL"
    assert load(ctx, "kstl revenue", str) == "KSTL"

    # do() isolated stack frame
    def compute_growth(c: ARCContext, prev_rev: float, curr_rev: float) -> float:
        p = load(c, "prev_rev", float)
        q = load(c, "curr_rev", float)
        return round((q / p - 1.0) * 100.0, 2)

    ctx.register_function("growth_rate", "calculate revenue growth percentage", compute_growth)
    assert do(ctx, "growth_rate", {"prev_rev": 1000.0, "curr_rev": 1200.0}) == 20.00
    with pytest.raises(KeyError):
        load(ctx, "prev_rev", float)  # popped with isolated stack frame!

    # extract + convert + invoke_tool + narrate + lm
    ticker = extract(ctx, "KSTL CY2025", "Extract ticker", str)
    year = extract(ctx, "KSTL CY2025", "Extract year", int)
    basis = extract(ctx, "KSTL CY2025", "Extract basis", str, allowed_values=["fiscal", "calendar"])
    assert (ticker, year, basis) == ("KSTL", 2025, "calendar")
    assert lm(ctx, "ping") == "ok-micro-step"

    rows = invoke_tool(ctx, "sql_query", {"sql": "SELECT status FROM companies WHERE ticker = ?", "params": [ticker]})
    assert rows == [{"status": "active"}]
    narrate(ctx, f"Checked {ticker} for {year}")
    assert len(ctx.narration) == 1

    # Guarded ARC precondition witness
    check_precondition(ctx, "ticker_nonempty", bool(ticker), True)
    with pytest.raises(PreconditionFailed, match="period_basis"):
        check_precondition(ctx, "period_basis", basis, "fiscal", reason="Compiled SQL groups by fiscal_year")


def test_router_and_ast_validation(tmp_path: Path) -> None:
    good_code = (
        "from open_arc.primitives import narrate\n"
        "def run_arc(ctx, query: str) -> float:\n"
        "    narrate(ctx, query)\n"
        "    return 42.0\n"
    )
    validate_generated_python(good_code)

    mod_file = tmp_path / "mod_ok.py"
    mod_file.write_text(good_code, encoding="utf-8")

    router = ARCRouter(ToyEmbedder(), threshold=0.75)
    router.register("mod_ok", "What was KSTL FY2025 revenue growth?", mod_file)

    hit = router.route("What was KSTL CY2025 revenue growth?")
    assert hit.hit is True
    ctx = ARCContext(extractor_client=make_mock_client([]))
    assert hit.entry is not None
    assert hit.entry.load_callable()(ctx, "hello") == 42.0

    with pytest.raises(ValueError, match="Disallowed import"):
        validate_generated_python("import subprocess\ndef run_arc(ctx, query: str):\n    return 1.0\n")


def test_phase2_benchmark_suite_integrity() -> None:
    from open_arc.benchmark_suite import build_phase2_db, generate_benchmark_suite

    conn = build_phase2_db()
    seeds, items = generate_benchmark_suite(conn)
    assert len(seeds) == 6
    assert len(items) >= 145
    assert len({it.item_id for it in items}) == len(items)
    assert all(isinstance(it.ground_truth, float) for it in items)
    kinds = {it.kind for it in items}
    assert kinds == {"equirational", "semantic_trap"}


def test_fastembed_router_masked_and_raw_modes(tmp_path: Path) -> None:
    from open_arc.router import FastEmbedBackend

    mod_file = tmp_path / "m.py"
    mod_file.write_text(
        "from open_arc.primitives import narrate\n"
        "def run_arc(ctx, query: str) -> float:\n"
        "    return 1.0\n",
        encoding="utf-8",
    )
    emb = FastEmbedBackend("BAAI/bge-small-en-v1.5", local_files_only=True)
    router = ARCRouter(emb, threshold=0.80)
    router.register("fy_rev", "What was ticker KSTL's FY2025 year-over-year revenue growth percentage?", mod_file)

    m_masked = router.route("What was ticker AETH's FY2025 year-over-year revenue growth percentage?", masked=True)
    m_raw = router.route("What was ticker AETH's FY2025 year-over-year revenue growth percentage?", masked=False)
    assert m_masked.hit is True and m_masked.score >= 0.99
    assert m_raw.hit is True and 0.80 <= m_raw.score < 0.99


