"""Backtesting for FinSight AI — do the predictions make money?

Converts a model's UP/DOWN/SIDEWAYS predictions on the held-out test period
into a simple trading strategy and compares it against buy-and-hold, including
transaction costs. The point is an honest reality check: a macro-F1 of ~0.34
may or may not survive contact with trading frictions.

Strategy (default "long_flat"):
    predicted UP        -> hold a long position (weight +1) for the next day
    predicted SIDEWAYS  -> stay in cash (weight 0)
    predicted DOWN      -> stay in cash (weight 0)
"long_short" also shorts on DOWN (weight -1).

Timing / no leakage:
    * The signal on day t uses only features available at day t.
    * We take the position at the close of day t and earn the return from
      t to t+1 (next-day return).
    * A transaction cost is charged whenever the position changes.

Run from the project root:
    python -m src.backtest.backtest                          # all tickers, LightGBM
    python -m src.backtest.backtest --model random_forest --strategy long_short
"""

import argparse
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import absolute_path, load_config
from src.data.features import load_processed
from src.models.baselines import scale_frame
from src.models.common import time_split
from src.data.features import LABEL_MAP

TRADING_DAYS = 252  # for annualising


def predict_test_signals(ticker: str, model_name: str, cfg) -> pd.DataFrame:
    """Predict labels on the test split and attach the realised next-day return."""
    models_dir = absolute_path(cfg.models.output_dir)
    model = joblib.load(models_dir / f"{ticker}_{model_name}.joblib")
    bundle = joblib.load(models_dir / f"{ticker}_scaler.joblib")
    scaler, feature_cols = bundle["scaler"], bundle["features"]

    df = load_processed(ticker)
    _, _, test = time_split(df, cfg)
    pred = model.predict(scale_frame(test, scaler, feature_cols))

    out = pd.DataFrame(index=test.index)
    out["pred"] = pred
    # Return earned by holding from this day's close to the next day's close.
    out["next_return"] = test["Close"].pct_change().shift(-1)
    return out.dropna()


def signals_to_position(pred: pd.Series, strategy: str) -> pd.Series:
    """Map predicted classes to a position weight per the chosen strategy."""
    position = pd.Series(0.0, index=pred.index)
    position[pred == LABEL_MAP["UP"]] = 1.0
    if strategy == "long_short":
        position[pred == LABEL_MAP["DOWN"]] = -1.0
    return position


def backtest_metrics(daily_returns: pd.Series, equity: pd.Series, n_trades: int) -> dict:
    """Summarise a return stream: growth, risk, and risk-adjusted performance."""
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    years = len(daily_returns) / TRADING_DAYS
    ann_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    ann_vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    active = daily_returns[daily_returns != 0]
    return {
        "total_return": round(float(total_return), 4),
        "annual_return": round(float(ann_return), 4),
        "annual_volatility": round(float(ann_vol), 4),
        "sharpe": round(float(sharpe), 3),
        "max_drawdown": round(float(drawdown.min()), 4),
        "win_rate": round(float((active > 0).mean()), 4) if len(active) else 0.0,
        "n_trades": int(n_trades),
    }


def run_ticker(ticker: str, model_name: str, strategy: str, cfg) -> dict:
    """Backtest one ticker; return metrics for the strategy and buy-and-hold."""
    signals = predict_test_signals(ticker, model_name, cfg)
    cost = cfg.backtest.transaction_cost
    capital = cfg.backtest.initial_capital

    position = signals_to_position(signals["pred"], strategy)
    # Cost charged on the change in position from the previous day.
    turnover = position.diff().abs().fillna(position.abs())
    strat_daily = position * signals["next_return"] - turnover * cost
    hold_daily = signals["next_return"]

    strat_equity = capital * (1 + strat_daily).cumprod()
    hold_equity = capital * (1 + hold_daily).cumprod()
    n_trades = int((turnover > 0).sum())

    result = {
        "ticker": ticker,
        "model": model_name,
        "strategy": strategy,
        "period": f"{signals.index.min().date()} -> {signals.index.max().date()}",
        "strategy_metrics": backtest_metrics(strat_daily, strat_equity, n_trades),
        "buy_hold_metrics": backtest_metrics(hold_daily, hold_equity, 1),
    }
    result["_curves"] = (strat_equity, hold_equity)  # for plotting; stripped before save
    return result


def plot_equity_grid(results: list[dict], model_name: str, strategy: str) -> None:
    """Save a 2x3 grid of strategy vs buy-and-hold equity curves."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, res in zip(axes.ravel(), results):
        strat_equity, hold_equity = res["_curves"]
        ax.plot(strat_equity.index, strat_equity, label="strategy", color="#2c7fb8")
        ax.plot(hold_equity.index, hold_equity, label="buy & hold", color="#888", ls="--")
        s = res["strategy_metrics"]
        ax.set_title(
            f"{res['ticker']} — strat {s['total_return']:+.1%} (Sharpe {s['sharpe']:.2f}) "
            f"vs B&H {res['buy_hold_metrics']['total_return']:+.1%}",
            fontsize=8,
        )
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    fig.suptitle(
        f"FinSight AI backtest — {model_name}, {strategy} strategy (test period)", fontsize=12
    )
    plt.tight_layout()
    plt.savefig(absolute_path("results") / "backtest_equity.png", dpi=130)
    plt.close()


def run_all(tickers, model_name: str, strategy: str) -> None:
    cfg = load_config()
    tickers = tickers or cfg.data.tickers

    results = [run_ticker(t, model_name, strategy, cfg) for t in tickers]
    plot_equity_grid(results, model_name, strategy)

    # Build a flat summary table and strip the un-serialisable curves before saving.
    rows = []
    for res in results:
        s, h = res["strategy_metrics"], res["buy_hold_metrics"]
        rows.append(
            {
                "ticker": res["ticker"],
                "strat_return": s["total_return"],
                "strat_sharpe": s["sharpe"],
                "strat_max_dd": s["max_drawdown"],
                "n_trades": s["n_trades"],
                "buyhold_return": h["total_return"],
                "buyhold_sharpe": h["sharpe"],
                "beats_buyhold": s["total_return"] > h["total_return"],
            }
        )
        del res["_curves"]

    summary = pd.DataFrame(rows)
    results_dir = absolute_path("results")
    summary.to_csv(results_dir / "backtest_summary.csv", index=False)
    (results_dir / "backtest_details.json").write_text(json.dumps(results, indent=2))

    print(f"Backtest — {model_name}, {strategy} strategy (test period):")
    print(summary.to_string(index=False))
    wins = int(summary["beats_buyhold"].sum())
    print(
        f"\nStrategy beat buy-and-hold on {wins}/{len(summary)} tickers. "
        f"Mean strategy Sharpe {summary['strat_sharpe'].mean():.2f} "
        f"vs buy-and-hold {summary['buyhold_sharpe'].mean():.2f}."
    )
    print("Reminder: test-period only, no slippage/liquidity modelling. Not financial advice.")
    print(f"Saved backtest_summary.csv, backtest_details.json, backtest_equity.png to {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest FinSight AI predictions")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    parser.add_argument(
        "--model",
        default="lightgbm",
        choices=["lightgbm", "random_forest", "logistic_regression"],
        help="Which saved baseline model to trade on",
    )
    parser.add_argument(
        "--strategy", default="long_flat", choices=["long_flat", "long_short"]
    )
    args = parser.parse_args()
    run_all(args.tickers, args.model, args.strategy)


if __name__ == "__main__":
    main()
