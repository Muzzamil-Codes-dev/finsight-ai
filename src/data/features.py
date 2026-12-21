"""Feature engineering and labelling for FinSight AI.

Takes the raw OHLCV CSVs from data/raw/ and produces one model-ready CSV
per ticker in data/processed/, containing:

  * Technical-indicator features (returns, volatility, SMA/EMA ratios,
    RSI, MACD, Bollinger bands, ATR, volume features)
  * The prediction target: future return over the configured horizon and
    its 3-class label  (DOWN=0, SIDEWAYS=1, UP=2)

Two leakage rules are enforced here:
  1. Every feature uses only *past* data (trailing windows / EWMs).
  2. The label uses only *future* data, and the final rows that have no
     future price yet are dropped.

Run from the project root:
    python -m src.data.features
"""

import argparse

import numpy as np
import pandas as pd

from src.config import absolute_path, load_config
from src.data.collect import OHLCV_COLUMNS, load_raw

# Integer encoding for the 3 classes. Kept ordinal (DOWN < SIDEWAYS < UP)
# so confusion matrices read naturally.
LABEL_MAP = {"DOWN": 0, "SIDEWAYS": 1, "UP": 2}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

# Columns that are NOT model inputs.
NON_FEATURE_COLUMNS = OHLCV_COLUMNS + ["future_return", "label", "label_end"]


# ---------------------------------------------------------------------------
# Indicator building blocks (pure pandas — no TA-Lib install headaches)
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing), range 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def compute_macd(close: pd.Series, fast: int, slow: int, signal: int):
    """MACD line, signal line and histogram (all in price units)."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram


def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Average True Range (Wilder's smoothing), in price units."""
    prev_close = df["Close"].shift(1)
    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, min_periods=period).mean()


# ---------------------------------------------------------------------------
# Feature + label pipeline
# ---------------------------------------------------------------------------

def add_features(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Append technical-indicator columns to an OHLCV DataFrame.

    Price-based features are stored as *ratios* (e.g. Close/SMA - 1) rather
    than raw levels: prices grow over the years (non-stationary), ratios stay
    on a comparable scale across time and across tickers.
    """
    f = cfg.features
    out = df.copy()
    close = out["Close"]
    daily_return = close.pct_change()

    # Returns over several past horizons
    for lag in f.return_lags:
        out[f"ret_{lag}d"] = close.pct_change(lag)

    # Rolling volatility of daily returns
    for window in f.volatility_windows:
        out[f"vol_{window}d"] = daily_return.rolling(window).std()

    # Price relative to its moving averages
    for window in f.sma_windows:
        sma = close.rolling(window).mean()
        out[f"close_sma{window}"] = close / sma - 1
    for window in f.ema_windows:
        ema = close.ewm(span=window, adjust=False).mean()
        out[f"close_ema{window}"] = close / ema - 1

    # RSI (already bounded 0-100)
    out[f"rsi_{f.rsi_period}"] = compute_rsi(close, f.rsi_period)

    # MACD, normalised by price so it is comparable across tickers
    macd, signal_line, histogram = compute_macd(close, f.macd.fast, f.macd.slow, f.macd.signal)
    out["macd"] = macd / close
    out["macd_signal"] = signal_line / close
    out["macd_hist"] = histogram / close

    # Bollinger bands: position inside the bands (%B) and relative width
    mid = close.rolling(f.bollinger.window).mean()
    std = close.rolling(f.bollinger.window).std()
    upper = mid + f.bollinger.num_std * std
    lower = mid - f.bollinger.num_std * std
    out["bb_pct_b"] = (close - lower) / (upper - lower)
    out["bb_width"] = (upper - lower) / mid

    # ATR as a fraction of price (relative daily range)
    out[f"atr_{f.atr_period}"] = compute_atr(out, f.atr_period) / close

    # Volume features
    out["volume_change"] = out["Volume"].pct_change()
    out["volume_sma20"] = out["Volume"] / out["Volume"].rolling(20).mean() - 1

    return out


def add_labels(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Append the future return and its 3-class label.

    future_return at day t = Close[t + horizon] / Close[t] - 1.
    The last `horizon` rows get NaN (their future is unknown) and are
    dropped later — never labelled.
    """
    horizon = cfg.labels.horizon_days
    out = df.copy()
    out["label_end"] = out.index.to_series().shift(-horizon)
    out["future_return"] = out["Close"].shift(-horizon) / out["Close"] - 1

    conditions = [
        out["future_return"] > cfg.labels.up_threshold,
        out["future_return"] < cfg.labels.down_threshold,
    ]
    out["label"] = np.select(
        conditions, [LABEL_MAP["UP"], LABEL_MAP["DOWN"]], default=LABEL_MAP["SIDEWAYS"]
    )
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the model-input columns (everything except OHLCV and targets)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def build_features(ticker: str, cfg) -> pd.DataFrame:
    """Full pipeline for one ticker: load raw -> features -> labels -> clean."""
    df = load_raw(ticker)
    df = add_features(df, cfg)
    df = add_labels(df, cfg)

    # Drop the indicator warm-up rows at the start (rolling-window NaNs) and
    # the unlabellable rows at the end (future_return NaN) in one pass.
    df = df.dropna()
    df["label"] = df["label"].astype(int)
    return df


def load_processed(ticker: str) -> pd.DataFrame:
    """Load a processed per-ticker CSV (used by all model modules)."""
    cfg = load_config()
    path = absolute_path(cfg.data.processed_dir) / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run 'python -m src.data.features' first"
        )
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def build_all(tickers: list[str] | None = None) -> None:
    """Build and save processed datasets for all tickers, plus a combined file."""
    cfg = load_config()
    tickers = tickers or cfg.data.tickers
    processed_dir = absolute_path(cfg.data.processed_dir)

    combined = []
    for ticker in tickers:
        df = build_features(ticker, cfg)
        df.to_csv(processed_dir / f"{ticker}.csv")

        counts = df["label"].value_counts().sort_index()
        dist = " | ".join(
            f"{LABEL_NAMES[k]} {v} ({v / len(df):.0%})" for k, v in counts.items()
        )
        print(f"[OK] {ticker}: {len(df)} rows, {len(get_feature_columns(df))} features - {dist}")

        with_ticker = df.copy()
        with_ticker.insert(0, "Ticker", ticker)
        combined.append(with_ticker)

    # One pooled file with a Ticker column — convenient for cross-ticker models.
    pd.concat(combined).to_csv(processed_dir / "all_tickers.csv")
    print(f"\nDone: per-ticker files + all_tickers.csv saved to {processed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features and labels for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    args = parser.parse_args()
    build_all(args.tickers)


if __name__ == "__main__":
    main()
