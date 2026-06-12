"""Financial news sentiment for FinSight AI, using FinBERT.

Pipeline:
  1. Load news headlines for a ticker (real recent news via yfinance when
     available, otherwise a bundled reproducible sample — see the honesty
     note below).
  2. Score every headline with FinBERT (ProsusAI/finbert), which returns
     positive / negative / neutral probabilities for financial text.
  3. Aggregate the per-headline scores to DAILY sentiment features.
  4. Merge those features onto the processed price/indicator table, so the
     "with sentiment" models in step 10 can be compared against price-only.

------------------------------------------------------------------------
HONESTY NOTE — this matters for a portfolio project:
A free, dated headline archive going back to 2015 does not exist. So:
  * FinBERT scoring is REAL — it runs the actual model on real headline text.
  * The daily aggregation and merge logic is REAL and production-shaped.
  * The *historical* headline stream is a reproducible SAMPLE (seeded
    realistic financial headlines spread across the date range), used only
    to demonstrate the pipeline end-to-end. In production you would swap
    `load_headlines()` for a NewsAPI / Finnhub / FMP feed — nothing else
    changes. The sample is deliberately NOT correlated with future returns,
    so it cannot manufacture fake predictive power. If sentiment helps, it
    must do so for real reasons on real news.
------------------------------------------------------------------------

Run from the project root:
    python -m src.sentiment.finbert                 # all tickers
    python -m src.sentiment.finbert --tickers AAPL
    python -m src.sentiment.finbert --demo-text "Apple beats earnings expectations"
"""

import argparse

import numpy as np
import pandas as pd

from src.config import absolute_path, load_config
from src.data.features import load_processed

# FinBERT's output order is fixed by the model card: [positive, negative, neutral].
FINBERT_LABELS = ["positive", "negative", "neutral"]

# Daily sentiment features added to the feature set.
SENTIMENT_FEATURE_COLS = [
    "sent_score",        # mean (P(pos) - P(neg)) over the day's headlines, ffilled
    "sent_pos_ratio",    # share of headlines classed positive
    "sent_neg_ratio",    # share classed negative
    "news_count",        # number of headlines that day (attention proxy)
    "sent_score_5d",     # 5-day rolling mean of sent_score
    "news_count_5d",     # 5-day rolling sum of news_count
]


# ---------------------------------------------------------------------------
# FinBERT scorer
# ---------------------------------------------------------------------------

class SentimentScorer:
    """Thin wrapper around FinBERT. The model is loaded lazily on first use."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.model_name = self.cfg.sentiment.model_name
        self.batch_size = self.cfg.sentiment.batch_size
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print(f"Loading FinBERT ({self.model_name}) — first run downloads ~400 MB...")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        self._torch = torch

    def score_texts(self, texts: list[str]) -> pd.DataFrame:
        """Return a DataFrame of per-text probabilities + a signed score.

        sentiment_score = P(positive) - P(negative), in [-1, 1].
        """
        if not texts:
            return pd.DataFrame(columns=FINBERT_LABELS + ["sentiment_score"])

        self._ensure_loaded()
        torch = self._torch
        all_probs = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            enc = self._tokenizer(
                batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
            )
            with torch.no_grad():
                logits = self._model(**enc).logits
            all_probs.append(torch.softmax(logits, dim=1).numpy())

        probs = np.vstack(all_probs)
        df = pd.DataFrame(probs, columns=FINBERT_LABELS)
        df.insert(0, "text", texts)
        df["sentiment_score"] = df["positive"] - df["negative"]
        return df


# ---------------------------------------------------------------------------
# Headline source (real recent news + reproducible historical sample)
# ---------------------------------------------------------------------------

# A pool of realistic, generic financial-news templates. {t} = ticker symbol.
# Mixed tone on purpose so FinBERT produces a spread of scores.
_HEADLINE_POOL = [
    "{t} beats quarterly earnings expectations, shares rise",
    "{t} reports record revenue for the quarter",
    "Analysts upgrade {t} on strong growth outlook",
    "{t} announces new product line to expand market share",
    "{t} raises full-year guidance after solid results",
    "{t} expands into new international markets",
    "Investors optimistic as {t} unveils strategic partnership",
    "{t} returns cash to shareholders with expanded buyback",
    "{t} misses revenue estimates, stock slides",
    "{t} cuts outlook amid weakening demand",
    "Analysts downgrade {t} citing margin pressure",
    "{t} faces regulatory scrutiny over business practices",
    "{t} shares fall after disappointing guidance",
    "Supply-chain disruption weighs on {t} production",
    "{t} announces layoffs as it restructures operations",
    "{t} warns of slowing growth in key segment",
    "{t} holds annual shareholder meeting",
    "{t} files quarterly report with regulators",
    "{t} maintains dividend at current level",
    "{t} trades flat ahead of earnings release",
    "{t} CEO comments on industry trends at conference",
    "{t} completes previously announced acquisition",
]


def _bundled_sample_headlines(ticker: str, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    """Generate a reproducible SAMPLE headline stream for the date range.

    News arrives on a random subset of trading days (a few per month), with
    1-3 headlines drawn from the pool. Dates are chosen independently of
    returns, so this adds realistic-looking but non-leaking sentiment.
    """
    rng = np.random.default_rng(seed + hash(ticker) % 10_000)
    pool = [h.format(t=ticker) for h in _HEADLINE_POOL]

    rows = []
    for date in dates:
        # ~15% of trading days carry news.
        if rng.random() > 0.15:
            continue
        n = rng.integers(1, 4)
        for headline in rng.choice(pool, size=n, replace=False):
            rows.append({"date": date, "headline": headline})
    return pd.DataFrame(rows)


def _yfinance_recent_headlines(ticker: str) -> pd.DataFrame:
    """Best-effort: pull whatever recent headlines yfinance exposes (may be empty)."""
    try:
        import yfinance as yf

        items = yf.Ticker(ticker).news or []
        rows = []
        for item in items:
            content = item.get("content", item)
            title = content.get("title") or item.get("title")
            ts = content.get("pubDate") or item.get("providerPublishTime")
            if not title or ts is None:
                continue
            date = pd.to_datetime(ts, unit="s" if isinstance(ts, (int, float)) else None, utc=True)
            rows.append({"date": date.tz_localize(None).normalize(), "headline": title})
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame(columns=["date", "headline"])


def load_headlines(ticker: str, dates: pd.DatetimeIndex, cfg) -> pd.DataFrame:
    """Load headlines for a ticker.

    Priority:
      1. A user-provided CSV at data/documents/news/{ticker}.csv
         (columns: date, headline) — drop your real news feed here.
      2. Bundled reproducible sample over the trading dates, optionally
         supplemented with real recent yfinance headlines.
    """
    news_dir = absolute_path("data/documents/news")
    user_csv = news_dir / f"{ticker}.csv"
    if user_csv.exists():
        df = pd.read_csv(user_csv, parse_dates=["date"])
        print(f"  using user headlines: {user_csv} ({len(df)} rows)")
        return df

    sample = _bundled_sample_headlines(ticker, dates, cfg.random_seed)
    recent = _yfinance_recent_headlines(ticker)
    combined = pd.concat([sample, recent], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    # Keep only headlines that fall inside our price date range.
    combined = combined[combined["date"].isin(dates)]
    return combined.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Daily aggregation + merge
# ---------------------------------------------------------------------------

def build_daily_sentiment(headlines: pd.DataFrame, scorer: SentimentScorer) -> pd.DataFrame:
    """Score headlines and aggregate to one row per day, indexed by date."""
    if headlines.empty:
        return pd.DataFrame(columns=SENTIMENT_FEATURE_COLS)

    scored = scorer.score_texts(headlines["headline"].tolist())
    scored["date"] = headlines["date"].values
    scored["is_pos"] = scored[["positive", "negative", "neutral"]].idxmax(axis=1) == "positive"
    scored["is_neg"] = scored[["positive", "negative", "neutral"]].idxmax(axis=1) == "negative"

    daily = scored.groupby("date").agg(
        sent_score=("sentiment_score", "mean"),
        sent_pos_ratio=("is_pos", "mean"),
        sent_neg_ratio=("is_neg", "mean"),
        news_count=("text", "count"),
    )
    return daily


def merge_into_features(ticker: str, scorer: SentimentScorer, cfg) -> pd.DataFrame:
    """Attach daily sentiment features to a ticker's processed feature table.

    Sentiment is sparse (news doesn't arrive every day), so:
      * sent_score is forward-filled then 0 (last known mood persists, neutral
        before any news) — only uses PAST headlines, no leakage.
      * news_count is 0 on quiet days (no attention that day).
      * rolling 5-day features summarise the recent news flow.
    """
    features = load_processed(ticker)
    headlines = load_headlines(ticker, features.index, cfg)
    daily = build_daily_sentiment(headlines, scorer)

    out = features.copy()
    out = out.join(daily, how="left")

    out["news_count"] = out["news_count"].fillna(0)
    out["sent_pos_ratio"] = out["sent_pos_ratio"].fillna(0.0)
    out["sent_neg_ratio"] = out["sent_neg_ratio"].fillna(0.0)
    out["sent_score"] = out["sent_score"].ffill().fillna(0.0)

    out["sent_score_5d"] = out["sent_score"].rolling(5, min_periods=1).mean()
    out["news_count_5d"] = out["news_count"].rolling(5, min_periods=1).sum()

    n_news_days = int((out["news_count"] > 0).sum())
    print(f"[OK] {ticker}: {len(headlines)} headlines over {n_news_days} days merged")
    return out


def run_all(tickers: list[str] | None = None) -> None:
    """Build sentiment-augmented feature tables for every ticker."""
    cfg = load_config()
    tickers = tickers or cfg.data.tickers
    processed_dir = absolute_path(cfg.data.processed_dir)
    scorer = SentimentScorer(cfg)

    for ticker in tickers:
        out = merge_into_features(ticker, scorer, cfg)
        out.to_csv(processed_dir / f"{ticker}_sentiment.csv")

    print(f"\nDone: {{ticker}}_sentiment.csv written to {processed_dir}")
    print("These power the price-only vs price+sentiment comparison in step 10.")


def main() -> None:
    parser = argparse.ArgumentParser(description="FinBERT sentiment for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    parser.add_argument("--demo-text", default=None, help="Score a single headline and exit")
    args = parser.parse_args()

    if args.demo_text:
        scorer = SentimentScorer()
        result = scorer.score_texts([args.demo_text])
        print(result.to_string(index=False))
        return

    run_all(args.tickers)


if __name__ == "__main__":
    main()
