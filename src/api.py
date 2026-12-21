"""Local research service. No browser action sends data to a remote model."""

import json
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.research import FILE, ROOT

app = FastAPI(title="FinSight")
sentiment = SentimentIntensityAnalyzer()


@app.get("/api/workspace")
def workspace():
    if not FILE.exists():
        raise HTTPException(
            503, "Run python -m src.data.collect then python -m src.research"
        )
    return FileResponse(FILE, headers={"Cache-Control": "no-store"})


def stats(r):
    equity = np.cumprod(1 + r)
    dd = equity / np.maximum.accumulate(np.maximum(equity, 1)) - 1
    tail = np.quantile(r, 0.05)
    return dict(
        total=equity[-1] - 1,
        cagr=equity[-1] ** (252 / len(r)) - 1,
        sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 1e-12 else 0.0,
        volatility=r.std() * np.sqrt(252),
        drawdown=dd.min(),
        var=tail,
        es=r[r <= tail].mean(),
        curve=equity.tolist(),
        underwater=dd.tolist(),
    )


def simulate(stocks, model, symbol, strategy, cost, borrow, threshold, months):
    dates = pd.DatetimeIndex(next(iter(stocks.values()))["dates"])
    start = dates[-1] - pd.DateOffset(months=months) if months else dates[0]
    prices = pd.DataFrame(
        {k: np.array(v["bars"])[:, 0] for k, v in stocks.items()}, index=dates
    )
    probs = {k: np.array(v["models"][model]["prob"]) for k, v in stocks.items()}
    scores = pd.DataFrame({k: p[:, 2] - p[:, 0] for k, p in probs.items()}, index=dates)
    if strategy == "rank":
        ranks = scores.rank(axis=1, method="first")
        signals = (
            (ranks > len(stocks) - 2).astype(float) - (ranks <= 2).astype(float)
        ) / 4
        benchmark = prices * 0 + 1 / len(stocks)
    else:
        p = probs[symbol]
        direction = np.where(p.max(axis=1) >= threshold, p.argmax(axis=1) - 1, 0)
        signals = prices * 0
        signals[symbol] = direction if strategy == "short" else np.maximum(direction, 0)
        benchmark = prices * 0
        benchmark[symbol] = 1
    # A decision after close t earns open[t+2] / open[t+1] - 1.
    returns = prices.pct_change().iloc[2:].loc[start:]

    def execute(weights):
        w = weights.shift(2).loc[returns.index]
        turnover = w.diff().fillna(w).abs().sum(axis=1)
        fees = (turnover * cost - w.clip(upper=0).sum(axis=1) * borrow / 252) / 10000
        return ((w * returns).sum(axis=1) - fees).to_numpy(), turnover, fees, w

    r, turn, fees, w = execute(signals)
    base = execute(benchmark)[0]
    # Circular moving-block bootstrap of paired daily return differences.
    rng = np.random.default_rng(42)
    indices = (
        rng.integers(len(r), size=(500, (len(r) + 19) // 20, 1)) + np.arange(20)
    ) % len(r)
    samples = (r - base)[indices.reshape(500, -1)[:, : len(r)]].mean(axis=1) * 252
    return dict(
        dates=returns.index.strftime("%Y-%m-%d").tolist(),
        strategy=stats(r),
        benchmark=stats(base),
        turnover=float(turn.sum()),
        cost=float(fees.sum()),
        changes=int((turn > 0).sum()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
        weights=w.values.tolist(),
        symbols=list(stocks),
    )


@app.get("/api/backtest")
def backtest(
    model: Literal["logistic_regression", "lightgbm", "random_forest"],
    symbol: str,
    strategy: Literal["rank", "long", "short"] = "long",
    cost: float = Query(10, ge=0, le=200),
    borrow: float = Query(100, ge=0, le=5000),
    threshold: float = Query(0.4, ge=0, le=1),
    months: int = Query(0, ge=0, le=60),
):
    stocks = json.loads(FILE.read_text())
    if symbol not in stocks:
        raise HTTPException(404, "Unknown stock")
    return simulate(stocks, model, symbol, strategy, cost, borrow, threshold, months)


@app.post("/api/text")
def text(payload: dict[str, str]):
    question = payload.get("question", "").strip()
    body = payload.get("body", "").strip()
    if len(body) > 100000 or len(question) > 500:
        raise HTTPException(422, "Input too long")
    if not question:
        return [
            dict(text=line, **sentiment.polarity_scores(line))
            for line in body.splitlines()
            if line.strip()
        ][:100]
    sources = (
        {"Pasted document": body}
        if body
        else {p.name: p.read_text() for p in (ROOT / "data/documents").glob("*.txt")}
    )
    paragraphs = [
        (name, i + 1, chunk)
        for name, doc in sources.items()
        for i, chunk in enumerate(doc.split("\n\n"))
        if chunk.strip()
    ]
    try:
        x = TfidfVectorizer(stop_words="english").fit_transform(
            [question] + [row[2] for row in paragraphs]
        )
    except ValueError:
        return []
    similarity = (x[1:] @ x[0].T).toarray().ravel()
    return [
        dict(source=paragraphs[i][0], paragraph=paragraphs[i][1], text=paragraphs[i][2])
        for i in np.argsort(-similarity)[:4]
        if similarity[i] > 0
    ]


app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True, check_dir=False))
