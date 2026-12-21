"""Local research service. No browser action sends data to a remote model."""

import json
import re
from itertools import islice
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.simulation import simulate
from src.accounts import router

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "workspace.json"

app = FastAPI(title="FinSight")
app.include_router(router)
sentiment = SentimentIntensityAnalyzer()


def _check_snapshot():
    if not FILE.exists():
        raise HTTPException(
            503, "Run python -m src.data.collect then python -m src.research"
        )


@app.get("/api/workspace")
def workspace():
    _check_snapshot()
    return FileResponse(FILE, headers={"Cache-Control": "no-store"})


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
    _check_snapshot()
    try:
        stocks = json.loads(FILE.read_text())
        if not isinstance(stocks, dict) or not stocks:
            raise ValueError("Missing stocks")
        if symbol not in stocks:
            raise HTTPException(404, "Unknown stock")
        return simulate(
            stocks, model, symbol, strategy, cost, borrow, threshold, months
        )
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        raise HTTPException(
            503,
            "Cannot simulate this snapshot. Rebuild with python -m src.research or review the selected costs.",
        ) from exc


@app.post("/api/text")
def text(payload: dict[str, str]):
    question = payload.get("question", "").strip()
    body = payload.get("body", "").strip()
    if len(body) > 100000 or len(question) > 500:
        raise HTTPException(422, "Input too long")
    if not question:
        lines = (line.strip() for line in body.splitlines() if line.strip())
        return [
            dict(text=line, **sentiment.polarity_scores(line))
            for line in islice(lines, 100)
        ]
    sources = (
        {"Pasted document": body}
        if body
        else {p.name: p.read_text() for p in (ROOT / "data/documents").glob("*.txt")}
    )
    paragraphs = [
        (name, i + 1, chunk)
        for name, doc in sources.items()
        for i, chunk in enumerate(re.split(r"\n\s*\n", doc))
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
        {
            "source": paragraphs[i][0],
            "paragraph": paragraphs[i][1],
            "text": paragraphs[i][2],
        }
        for i in np.argsort(-similarity)[:4]
        if similarity[i] > 0
    ]


@app.get("/api/strategies")
def strategies(
    kind: Literal[
        "pairs",
        "variance",
        "parity",
        "momentum",
        "reversal",
        "garch",
        "regime",
        "blend",
    ],
    first: str,
    second: str,
    cost: float = Query(10, ge=0, le=100),
    level: float = Query(2, gt=0, le=100),
    model: Literal["lightgbm", "random_forest", "logistic_regression"] = "lightgbm",
):
    from src.strategies import study

    _check_snapshot()
    try:
        return study(
            json.loads(FILE.read_text()), kind, first, second, cost, level, model
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/instruments")
def instruments():
    from src.strategies import prices

    _check_snapshot()
    return list(prices(json.loads(FILE.read_text()))[1])


app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True, check_dir=False))
