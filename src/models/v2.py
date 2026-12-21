"""FinSight AI v2 — improved setup.

The v1 baseline sits near random (~0.34 mean macro-F1) because of how the
prediction task is *defined*, not just how it's modelled: a ±1% band at a
5-day horizon catches mostly daily noise, the classes are imbalanced, and
each model only sees its single ticker's history.

v2 changes four things, in priority order:

  1. **Wider labels on a longer horizon** (±2% / 10 days) — turns a noisy
     3-class problem into one with cleaner separation. Some of the gain
     vs v1 is therefore from making the task easier; we report this openly.
  2. **Market-context features** — SPY return / volatility / 20-day return.
     A stock's direction depends strongly on what the broad market did.
  3. **Extra technical features** — Stochastic %K/%D, OBV (% change), and
     5-day return skew / kurtosis.
  4. **Pooled cross-ticker training** — single LightGBM trained on all six
     tickers with `ticker_id` as a feature. ~6× more data and a model that
     can share patterns across tickers; per-ticker metrics still reported.

Plus: small **hyperparameter grid** with TimeSeriesSplit CV (no leakage —
the search runs on the training portion only; val/test are untouched).

Run from the project root:
    python -m src.models.v2
"""

import argparse
import json
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import absolute_path, load_config
from src.data.collect import load_raw
from src.data.features import LABEL_MAP, LABEL_NAMES, add_features, add_labels
from src.evaluation.metrics import classification_metrics
from src.models.common import date_folds, time_split

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

V2_LABEL_NAMES = LABEL_NAMES  # same 3 classes, different thresholds
NON_FEATURE = {"Open", "High", "Low", "Close", "Volume", "future_return", "label", "label_end"}


# ---------------------------------------------------------------------------
# Extra features layered on top of v1's add_features()
# ---------------------------------------------------------------------------

def _stochastic(df: pd.DataFrame, period: int = 14, smooth: int = 3):
    """Stochastic Oscillator %K and %D — momentum within the recent range."""
    low_min = df["Low"].rolling(period).min()
    high_max = df["High"].rolling(period).max()
    k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(smooth).mean()
    return k, d


def _obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume — cumulative signed volume."""
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append v2-only features. df is assumed to already carry v1 indicators."""
    out = df.copy()
    k, d = _stochastic(out)
    out["stoch_k"] = k / 100
    out["stoch_d"] = d / 100

    # OBV in price-comparable units: percentage change of OBV.
    obv = _obv(out)
    out["obv_pct"] = obv.pct_change(20)

    # Higher moments of recent daily returns — tail risk / regime hints.
    daily = out["Close"].pct_change()
    out["ret_skew_20d"] = daily.rolling(20).skew()
    out["ret_kurt_20d"] = daily.rolling(20).kurt()
    return out


# ---------------------------------------------------------------------------
# Market-context (SPY) features
# ---------------------------------------------------------------------------

def build_market_context(cfg) -> pd.DataFrame:
    """Download SPY (cached) and produce a daily market-context feature frame."""
    cache = absolute_path(cfg.data.raw_dir) / f"{cfg.v2.market_ticker}.csv"
    if cache.exists():
        spy = pd.read_csv(cache, index_col="Date", parse_dates=True)
    else:
        import yfinance as yf

        print(f"Downloading {cfg.v2.market_ticker} for market context...")
        spy = yf.download(
            cfg.v2.market_ticker,
            start=cfg.data.start_date,
            end=cfg.data.end_date,
            auto_adjust=True,
            progress=False,
        )
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = spy.columns.get_level_values(0)
        spy = spy[["Open", "High", "Low", "Close", "Volume"]].dropna()
        spy.index.name = "Date"
        spy.to_csv(cache)

    daily = spy["Close"].pct_change()
    ctx = pd.DataFrame(index=spy.index)
    ctx["mkt_ret_1d"] = daily
    ctx["mkt_ret_5d"] = spy["Close"].pct_change(5)
    ctx["mkt_ret_20d"] = spy["Close"].pct_change(20)
    ctx["mkt_vol_20d"] = daily.rolling(20).std()
    return ctx


# ---------------------------------------------------------------------------
# v2 labels
# ---------------------------------------------------------------------------

def add_v2_labels(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Append future return + 3-class label using v2 horizon and thresholds."""
    out = df.copy()
    h = cfg.v2.horizon_days
    out["label_end"] = out.index.to_series().shift(-h)
    out["future_return"] = out["Close"].shift(-h) / out["Close"] - 1
    conditions = [
        out["future_return"] > cfg.v2.up_threshold,
        out["future_return"] < cfg.v2.down_threshold,
    ]
    out["label"] = np.select(
        conditions, [LABEL_MAP["UP"], LABEL_MAP["DOWN"]], default=LABEL_MAP["SIDEWAYS"]
    )
    return out


# ---------------------------------------------------------------------------
# Build the pooled v2 dataset
# ---------------------------------------------------------------------------

def build_pool(cfg) -> pd.DataFrame:
    """Per-ticker: v1 features + v2 extras + market context + v2 labels; concat."""
    market = build_market_context(cfg)
    pieces = []
    for tid, ticker in enumerate(cfg.data.tickers):
        df = load_raw(ticker)
        df = add_features(df, cfg)        # v1 technical features
        df = add_extra_features(df)       # v2 extras
        df = df.join(market, how="left")  # SPY context
        df = add_v2_labels(df, cfg)
        df = df.dropna()

        df.insert(0, "ticker_id", tid)
        df["label"] = df["label"].astype(int)
        pieces.append(df)
    pool = pd.concat(pieces).sort_index()
    return pool


# ---------------------------------------------------------------------------
# Train + evaluate
# ---------------------------------------------------------------------------

def _feature_cols(df: pd.DataFrame) -> list[str]:
    return ["ticker_id"] + [c for c in df.columns if c not in NON_FEATURE and c != "ticker_id"]


def tune_and_fit(X_train, frame, cfg):
    """Time-series CV grid search on the train portion only."""
    grid = {
        "n_estimators": cfg.v2.hyperparam_grid.n_estimators,
        "learning_rate": cfg.v2.hyperparam_grid.learning_rate,
        "num_leaves": cfg.v2.hyperparam_grid.num_leaves,
        "min_child_samples": cfg.v2.hyperparam_grid.min_child_samples,
    }
    base = LGBMClassifier(
        class_weight="balanced", random_state=cfg.random_seed, verbosity=-1
    )
    search = GridSearchCV(
        base,
        param_grid=grid,
        cv=list(date_folds(frame)),
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, frame["label"].to_numpy())
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def run() -> None:
    cfg = load_config()
    results_dir = absolute_path(cfg.models.results_dir)
    models_dir = absolute_path(cfg.models.output_dir)

    print("Building v2 pool (extended features + SPY context + ±2%/10d labels)...")
    pool = build_pool(cfg)
    feature_cols = _feature_cols(pool)
    print(
        f"Pool ready: {len(pool):,} rows, {len(feature_cols)} features, "
        f"{pool['ticker_id'].nunique()} tickers."
    )

    # Same chronological split as v1. Fit scaler on TRAIN only.
    train, val, test = time_split(pool, cfg)
    print(f"Split rows  train={len(train):,}  val={len(val):,}  test={len(test):,}")

    cont_cols = [c for c in feature_cols if c != "ticker_id"]
    scaler = StandardScaler().fit(train[cont_cols])

    def X(frame):
        scaled = pd.DataFrame(
            scaler.transform(frame[cont_cols]), columns=cont_cols, index=frame.index
        )
        scaled.insert(0, "ticker_id", frame["ticker_id"].values)
        return scaled

    print("\nHyperparameter search (TimeSeriesSplit, n_splits=3)...")
    best_model, best_params, cv_score = tune_and_fit(train[feature_cols], train, cfg)
    print(f"Best CV macro-F1: {cv_score:.3f}    params: {best_params}")

    # Refit on train + val for the final model used on test.
    train_val = pd.concat([train, val])
    final = LGBMClassifier(
        **best_params, class_weight="balanced",
        random_state=cfg.random_seed, verbosity=-1,
    ).fit(X(train_val), train_val["label"].to_numpy())

    joblib.dump(final, models_dir / "v2_lightgbm_pooled.joblib")
    joblib.dump({"scaler": scaler, "features": cont_cols, "tickers": cfg.data.tickers},
                models_dir / "v2_scaler.joblib")

    # Per-ticker metrics on the held-out test slice.
    v2_metrics, comparison_rows = {}, []
    v1_path = results_dir / "baseline_metrics.json"
    v1 = json.loads(v1_path.read_text()) if v1_path.exists() else {}

    print("\nPer-ticker test metrics (v2 pooled LightGBM):")
    for tid, ticker in enumerate(cfg.data.tickers):
        sub = test[test["ticker_id"] == tid]
        if len(sub) == 0:
            continue
        y_true = sub["label"].to_numpy()
        y_pred = final.predict(X(sub))
        m = classification_metrics(y_true, y_pred)
        v2_metrics[ticker] = m

        v1_f1 = v1.get(ticker, {}).get("lightgbm", {}).get("test", {}).get("macro_f1")
        delta = m["macro_f1"] - v1_f1 if v1_f1 is not None else None
        print(
            f"  {ticker}: macro-F1 {m['macro_f1']:.3f}  "
            f"acc {m['accuracy']:.3f}  dir-acc {m['directional_accuracy']:.3f}"
            + (f"   v1 was {v1_f1:.3f}   delta {delta:+.3f}" if v1_f1 is not None else "")
        )
        comparison_rows.append(
            {"ticker": ticker, "v1_macro_f1": v1_f1, "v2_macro_f1": round(m["macro_f1"], 4),
             "delta": round(delta, 4) if delta is not None else None}
        )

    # Save metrics + comparison table + bar chart.
    (results_dir / "v2_metrics.json").write_text(
        json.dumps(
            {"best_params": best_params, "best_cv_macro_f1": cv_score, "per_ticker": v2_metrics},
            indent=2,
        )
    )
    comp = pd.DataFrame(comparison_rows)
    comp.to_csv(results_dir / "v2_vs_v1.csv", index=False)

    v2_mean = comp["v2_macro_f1"].mean()
    v1_mean = comp["v1_macro_f1"].mean() if comp["v1_macro_f1"].notna().all() else None
    print(f"\nMean macro-F1:  v2 {v2_mean:.3f}" + (f"  vs  v1 {v1_mean:.3f}" if v1_mean else ""))

    # Plot v1 vs v2.
    if comp["v1_macro_f1"].notna().all():
        ax = comp.set_index("ticker")[["v1_macro_f1", "v2_macro_f1"]].plot(
            kind="bar", figsize=(10, 5), color=["#bbbbbb", "#2c7fb8"]
        )
        ax.set_ylabel("Test macro-F1")
        ax.set_title("FinSight AI — v1 (±1%/5d, per-ticker) vs v2 (±2%/10d, pooled+tuned)")
        ax.axhline(1 / 3, color="grey", ls="--", lw=1, label="random (0.33)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(results_dir / "v2_vs_v1.png", dpi=130)
        plt.close()

    print(f"\nSaved v2_metrics.json, v2_vs_v1.csv, v2_vs_v1.png in {results_dir}")
    print("Caveat: part of the v2 gain comes from a wider label band on a longer "
          "horizon (an easier target) — not pure model improvement. Both numbers "
          "are reported so the comparison stays honest.")


def run_v21() -> None:
    """v2.1 — keep v1 labels (apples-to-apples) and per-ticker training.

    Strips the two v2 changes that didn't help (pooling, wider/longer labels),
    keeps the change with the cleanest rationale (extra features + SPY context),
    and adds a per-ticker LightGBM hyperparameter search.
    """
    cfg = load_config()
    results_dir = absolute_path(cfg.models.results_dir)
    market = build_market_context(cfg)

    v1_path = results_dir / "baseline_metrics.json"
    v1 = json.loads(v1_path.read_text()) if v1_path.exists() else {}

    rows, v21_metrics = [], {}
    print("v2.1 — per-ticker LightGBM, v1 labels (±1%/5d), v2 features + SPY context, tuned.")
    for ticker in cfg.data.tickers:
        df = load_raw(ticker)
        df = add_features(df, cfg)        # v1 technical features
        df = add_extra_features(df)       # v2 extras (Stoch, OBV, skew, kurt)
        df = df.join(market, how="left")  # SPY context
        df = add_labels(df, cfg)          # v1 labels — preserves apples-to-apples
        df = df.dropna()
        df["label"] = df["label"].astype(int)

        feature_cols = [c for c in df.columns if c not in NON_FEATURE]
        train, val, test = time_split(df, cfg)
        scaler = StandardScaler().fit(train[feature_cols])

        def X(frame, cols=feature_cols, sc=scaler):
            return pd.DataFrame(sc.transform(frame[cols]), columns=cols, index=frame.index)

        best, params, cv = tune_and_fit(train[feature_cols], train, cfg)
        train_val = pd.concat([train, val])
        final = LGBMClassifier(
            **params, class_weight="balanced",
            random_state=cfg.random_seed, verbosity=-1,
        ).fit(X(train_val), train_val["label"].to_numpy())

        y_pred = final.predict(X(test))
        m = classification_metrics(test["label"].to_numpy(), y_pred)
        v21_metrics[ticker] = {"best_params": params, "metrics": m, "cv_macro_f1": cv}

        v1_f1 = v1.get(ticker, {}).get("lightgbm", {}).get("test", {}).get("macro_f1")
        delta = m["macro_f1"] - v1_f1 if v1_f1 is not None else None
        print(
            f"  {ticker}: macro-F1 {m['macro_f1']:.3f}  "
            f"acc {m['accuracy']:.3f}  dir-acc {m['directional_accuracy']:.3f}"
            + (f"   v1 {v1_f1:.3f}   delta {delta:+.3f}" if v1_f1 is not None else "")
        )
        rows.append(
            {"ticker": ticker, "v1_macro_f1": v1_f1, "v21_macro_f1": round(m["macro_f1"], 4),
             "delta": round(delta, 4) if delta is not None else None}
        )

    (results_dir / "v21_metrics.json").write_text(json.dumps(v21_metrics, indent=2))
    comp = pd.DataFrame(rows)
    comp.to_csv(results_dir / "v21_vs_v1.csv", index=False)

    v1_mean = comp["v1_macro_f1"].mean()
    v21_mean = comp["v21_macro_f1"].mean()
    delta_mean = v21_mean - v1_mean
    print(f"\nMean test macro-F1: v1 {v1_mean:.3f} -> v2.1 {v21_mean:.3f}  ({delta_mean:+.3f})")
    print("Wins:", int((comp["delta"] > 0).sum()), "/", len(comp))

    ax = comp.set_index("ticker")[["v1_macro_f1", "v21_macro_f1"]].plot(
        kind="bar", figsize=(10, 5), color=["#bbbbbb", "#1b8a5a"]
    )
    ax.set_ylabel("Test macro-F1")
    ax.set_title("FinSight AI — v1 vs v2.1 (per-ticker LGBM, +SPY +extra features, tuned)")
    ax.axhline(1 / 3, color="grey", ls="--", lw=1, label="random (0.33)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "v21_vs_v1.png", dpi=130)
    plt.close()
    print(f"Saved v21_metrics.json, v21_vs_v1.csv, v21_vs_v1.png in {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2/v2.1 LightGBM variants")
    parser.add_argument(
        "--mode",
        choices=["v2", "v21"],
        default="v2",
        help="v2: pooled + wider labels (failed). v21: per-ticker + v1 labels + extra features.",
    )
    args = parser.parse_args()
    (run_v21 if args.mode == "v21" else run)()


if __name__ == "__main__":
    main()
