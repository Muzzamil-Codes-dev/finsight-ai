"""Stock price data collection for FinSight AI.

Downloads daily OHLCV (Open, High, Low, Close, Volume) history for every
ticker listed in config/config.yaml using yfinance, and saves one CSV per
ticker into data/raw/. Prices are adjusted for splits and dividends so
returns computed later are correct.

Run from the project root:
    python -m src.data.collect                  # all tickers from config
    python -m src.data.collect --tickers AAPL MSFT
"""

import argparse

import pandas as pd

from src.config import absolute_path, load_config

# Columns we keep, in a fixed order, so every downstream module can rely on them.
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def completed_sessions(
    df: pd.DataFrame, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Exclude partial US bars. On early closes, wait until the regular close too."""
    clock = (
        pd.Timestamp.now(tz="America/New_York")
        if now is None
        else now.tz_convert("America/New_York")
    )
    midnight = clock.normalize().tz_localize(None)
    cutoff = midnight if clock.hour < 16 else midnight + pd.Timedelta(days=1)
    return df.loc[df.index.tz_localize(None) < cutoff]


def download_ticker(ticker: str, start_date: str, end_date: str | None) -> pd.DataFrame:
    """Download daily OHLCV data for one ticker and return a clean DataFrame."""
    # Imported lazily so test/CI environments don't need yfinance just to load
    # the constants and the CSV reader below.
    import yfinance as yf

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,  # None = up to today
        auto_adjust=True,  # adjust prices for splits and dividends
        progress=False,
    )

    if df is None or df.empty:
        raise ValueError(f"no data returned for '{ticker}' — check the symbol")

    # Newer yfinance versions return MultiIndex columns like ('Close', 'AAPL')
    # even for a single ticker; flatten them to plain names.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[OHLCV_COLUMNS].copy()
    df.index.name = "Date"

    # Basic cleaning: drop rows with missing values, enforce chronological order.
    df = df.dropna().sort_index()
    return completed_sessions(df)


def load_raw(ticker: str) -> pd.DataFrame:
    """Load a previously downloaded raw CSV (used by the feature pipeline)."""
    cfg = load_config()
    path = absolute_path(cfg.data.raw_dir) / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run 'python -m src.data.collect' first"
        )
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def collect_all(tickers: list[str] | None = None) -> pd.DataFrame:
    """Download and save data for the given tickers (default: config list).

    Returns a small summary DataFrame (rows, date range) per ticker.
    """
    cfg = load_config()
    tickers = tickers or cfg.data.tickers
    raw_dir = absolute_path(cfg.data.raw_dir)

    summary = []
    staged = {}
    for ticker in tickers:
        try:
            df = download_ticker(ticker, cfg.data.start_date, cfg.data.end_date)
        except Exception as exc:
            print(f"[FAIL] {ticker}: {exc}")
            continue

        if df.empty:
            raise ValueError(f"{ticker} has no completed sessions.")
        staged[ticker] = df

    if len(staged) != len(set(tickers)):
        raise RuntimeError("Incomplete download. Previous files were left untouched.")

    for ticker, df in staged.items():
        out_path = raw_dir / f"{ticker}.csv"
        df.to_csv(out_path)
        print(
            f"[OK]   {ticker}: {len(df)} rows "
            f"({df.index.min().date()} -> {df.index.max().date()}) -> {out_path.name}"
        )
        summary.append(
            {
                "ticker": ticker,
                "rows": len(df),
                "first_date": df.index.min().date(),
                "last_date": df.index.max().date(),
            }
        )

    return pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OHLCV data for FinSight AI")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Override the ticker list from config.yaml (e.g. --tickers AAPL MSFT)",
    )
    args = parser.parse_args()

    summary = collect_all(args.tickers)
    if summary.empty:
        raise SystemExit("No data was downloaded — check your connection/tickers.")
    print(f"\nDone: {len(summary)} ticker(s) saved to data/raw/")


if __name__ == "__main__":
    main()
