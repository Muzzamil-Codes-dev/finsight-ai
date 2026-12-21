"""Synthetic examples check execution timing, accounting and API responses."""

import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from src.simulation import simulate, stats

UP = [0.1, 0.1, 0.8]
DOWN = [0.8, 0.1, 0.1]


def stock(opens, probabilities):
    return {
        "dates": pd.bdate_range("2025-01-02", periods=len(opens))
        .strftime("%Y-%m-%d")
        .tolist(),
        "bars": [[v, v, v, v, 1] for v in opens],
        "models": {"lightgbm": {"prob": probabilities}},
    }


def test_forecasts_require_two_opens_and_charge_only_short_borrow():
    # The 50→100 gap predates execution. The last two signals cannot earn a return.
    stocks = {
        "A": stock([50, 100, 110, 99, 110], [UP, DOWN, [0.3, 0.3, 0.4], UP, DOWN])
    }
    result = simulate(stocks, "lightgbm", "A", "short", 0, 252, 0.5, 0)
    assert result["dates"] == stocks["A"]["dates"][2:]
    assert result["weights"] == [[1], [-1], [0]]
    assert result["cost"] == pytest.approx(0.0001)
    assert result["strategy"]["curve"] == pytest.approx(
        [1.1, 1.1 * 1.0999, 1.1 * 1.0999]
    )
    assert result["benchmark"]["curve"] == pytest.approx([1.1, 0.99, 1.1])


def test_long_benchmark_matches_strategy_with_entry_fee_and_no_exit():
    stocks = {"A": stock([99, 100, 90, 110], [UP] * 4)}
    result = simulate(stocks, "lightgbm", "A", "long", 100, 100, 0.5, 0)
    assert result["strategy"] == result["benchmark"]
    # With a 1% fee the initial cash buys 1 / 1.01 units of notional.
    assert result["strategy"]["total"] == pytest.approx(1.1 / 1.01 - 1)
    assert result["strategy"]["drawdown"] == pytest.approx(0.9 / 1.01 - 1)
    assert result["changes"] == 1
    assert result["turnover"] == pytest.approx(1 / 1.01)
    assert result["interval"] == [0, 0]


def test_ranked_book_rebalances_drift_even_when_ranks_are_unchanged():
    stocks = {
        name: stock([100, 100, end, end], [p] * 4)
        for name, end, p in [
            ("A", 110, UP),
            ("B", 90, UP),
            ("C", 100, DOWN),
            ("D", 100, DOWN),
        ]
    }
    r = simulate(stocks, "lightgbm", "A", "rank", 0, 0, 0.95, 0)
    assert r["weights"] == [[0.25, 0.25, -0.25, -0.25]] * 2
    # Beginning of day two requires selling 2.5% of A and buying 2.5% of B.
    assert r["turnover"] == pytest.approx(1.05)
    assert r["changes"] == 2
    paid = simulate(stocks, "lightgbm", "A", "rank", 10, 0, 0.95, 0)
    assert paid["cost"] == pytest.approx(0.001 * paid["turnover"])
    assert paid["strategy"]["total"] < r["strategy"]["total"]


def test_no_arbitrary_bets_on_identical_rank_scores():
    stocks = {
        name: stock([100, 100, end], [UP] * 3)
        for name, end in zip("ABCD", [101, 101, 99, 99])
    }
    r = simulate(stocks, "lightgbm", "A", "rank", 10, 100, 0.5, 0)
    assert r["weights"] == [[0.0] * 4]
    assert r["turnover"] == r["cost"] == r["strategy"]["total"] == 0


def test_month_filter_preserves_lag_and_resets_starting_capital():
    stocks = {"A": stock([100] * 60, [UP] * 60)}
    dates = stocks["A"]["dates"]
    cutoff = (pd.Timestamp(dates[-1]) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    expected = [d for d in dates if d >= cutoff]
    result = simulate(stocks, "lightgbm", "A", "long", 10, 0, 0.5, 1)
    assert result["dates"] == expected
    assert result["strategy"]["curve"][0] == pytest.approx(1 / 1.001)


def test_signed_risk_tail_and_first_day_drawdown():
    r = np.array([-0.2, -0.1] + [0.0] * 38)
    s = stats(r)
    assert s["drawdown"] == pytest.approx(-0.28)
    assert s["es"] == pytest.approx(-0.15)
    assert s["volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))


@pytest.fixture
def request_api(monkeypatch, tmp_path):
    # Keep simulation tests runnable with the small, non-web test dependencies.
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    pytest.importorskip("vaderSentiment")
    from src import api

    monkeypatch.setattr(api, "FILE", tmp_path / "workspace.json")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    transport = httpx.ASGITransport(app=api.app)

    def send(method, path, **kwargs):
        async def request():
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(request())

    return send


def test_workspace_and_backtest_http_contract(request_api, tmp_path):
    path = "/api/backtest?model=lightgbm&symbol=A"
    assert request_api("GET", "/api/workspace").status_code == 503
    assert request_api("GET", path).status_code == 503
    stocks = {"A": stock([100, 100, 101, 102], [UP] * 4)}
    file = tmp_path / "workspace.json"
    file.write_text(json.dumps(stocks))
    assert request_api("GET", "/api/workspace").json() == stocks
    response = request_api("GET", path)
    assert response.status_code == 200
    assert response.json()["dates"] == stocks["A"]["dates"][2:]
    assert request_api("GET", path + "BC").status_code == 404
    for query in ["cost=-1", "threshold=2", "months=-1", "borrow=-10", "strategy=bad"]:
        assert request_api("GET", path + "&" + query).status_code == 422
    stocks["A"]["bars"][1][0] = 0
    file.write_text(json.dumps(stocks))
    assert request_api("GET", path).status_code == 503


def test_document_search_returns_cited_passage_and_limited_headlines(request_api):
    payload = {
        "body": "Revenue rose.\r\n\r\nSupply chain concerns.",
        "question": "supply chain",
    }
    response = request_api("POST", "/api/text", json=payload)
    assert response.json() == [
        {"source": "Pasted document", "paragraph": 2, "text": "Supply chain concerns."}
    ]
    headlines = request_api(
        "POST", "/api/text", json={"body": "Great news!\n" * 101}
    ).json()
    assert len(headlines) == 100
    assert headlines[0]["compound"] > 0
    assert (
        request_api("POST", "/api/text", json={"question": "x" * 501}).status_code
        == 422
    )
