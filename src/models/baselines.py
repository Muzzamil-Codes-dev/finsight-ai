"""Baseline classical-ML models for FinSight AI.

Trains three baselines per ticker on the chronological train split:

  * Logistic Regression — linear baseline; if deep models can't beat this,
    they aren't learning anything non-linear.
  * Random Forest — bagged trees, robust non-linear baseline.
  * LightGBM — gradient-boosted trees, usually the strongest tabular model.

Anti-leakage rules applied here (and reused by the deep models later):
  * chronological train/val/test split (src.models.common.time_split)
  * StandardScaler fitted on the TRAIN split only
  * class_weight="balanced" because UP dominates the label distribution

Artifacts:
  models/{ticker}_scaler.joblib            fitted scaler + feature list
  models/{ticker}_{model}.joblib           trained model
  results/baseline_metrics.json            full metrics (per ticker/model/split)
  results/baseline_comparison.csv          flat table of headline metrics

Run from the project root:
    python -m src.models.baselines
    python -m src.models.baselines --tickers AAPL
"""

import argparse
import json

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import absolute_path, load_config
from src.data.features import get_feature_columns, load_processed
from src.evaluation.metrics import classification_metrics, scalar_metrics
from src.models.common import time_split


def scale_frame(frame: pd.DataFrame, scaler, feature_cols: list[str]) -> pd.DataFrame:
    """Scale features but keep a named DataFrame.

    Returning a DataFrame (not a bare numpy array) keeps feature names
    attached to the models — which silences sklearn/LightGBM warnings and
    lets SHAP label its plots properly later.
    """
    return pd.DataFrame(
        scaler.transform(frame[feature_cols]), columns=feature_cols, index=frame.index
    )


def build_models(cfg) -> dict:
    """Instantiate the three baselines with hyperparameters from config."""
    b = cfg.models.baselines
    seed = cfg.random_seed
    return {
        "logistic_regression": LogisticRegression(
            max_iter=b.logistic_regression.max_iter,
            C=b.logistic_regression.C,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=b.random_forest.n_estimators,
            max_depth=b.random_forest.max_depth,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=b.lightgbm.n_estimators,
            learning_rate=b.lightgbm.learning_rate,
            num_leaves=b.lightgbm.num_leaves,
            class_weight="balanced",
            random_state=seed,
            verbosity=-1,
        ),
    }


def train_ticker(ticker: str, cfg) -> dict:
    """Train all baselines for one ticker; return nested metrics."""
    df = load_processed(ticker)
    feature_cols = get_feature_columns(df)
    train, val, test = time_split(df, cfg)

    # Scaler is fitted on train only, then applied unchanged to val/test —
    # fitting on all data would leak future means/stds into the past.
    scaler = StandardScaler().fit(train[feature_cols])

    models_dir = absolute_path(cfg.models.output_dir)
    # Saved with the feature list so any later consumer (deep models, the
    # inference client) scales inputs exactly the same way.
    joblib.dump(
        {"scaler": scaler, "features": feature_cols},
        models_dir / f"{ticker}_scaler.joblib",
    )

    X_train = scale_frame(train, scaler, feature_cols)
    y_train = train["label"].to_numpy()

    results = {}
    for name, model in build_models(cfg).items():
        model.fit(X_train, y_train)
        joblib.dump(model, models_dir / f"{ticker}_{name}.joblib")

        results[name] = {}
        for split_name, frame in [("val", val), ("test", test)]:
            y_pred = model.predict(scale_frame(frame, scaler, feature_cols))
            results[name][split_name] = classification_metrics(
                frame["label"].to_numpy(), y_pred
            )

    print(
        f"[OK] {ticker}: train {len(train)} / val {len(val)} / test {len(test)} rows - "
        + ", ".join(
            f"{name} test macro-F1 {res['test']['macro_f1']:.3f}"
            for name, res in results.items()
        )
    )
    return results


def run_all(tickers: list[str] | None = None) -> None:
    """Train baselines for every ticker and save metrics + comparison table."""
    cfg = load_config()
    tickers = tickers or cfg.data.tickers
    results_dir = absolute_path(cfg.models.results_dir)

    all_metrics = {ticker: train_ticker(ticker, cfg) for ticker in tickers}

    with open(results_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    # Flat headline table: one row per ticker x model x split.
    rows = [
        {"ticker": t, "model": m, "split": s, **scalar_metrics(metrics)}
        for t, models in all_metrics.items()
        for m, splits in models.items()
        for s, metrics in splits.items()
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(results_dir / "baseline_comparison.csv", index=False)

    print("\nTest-set macro-F1 by ticker and model:")
    pivot = (
        comparison[comparison["split"] == "test"]
        .pivot(index="ticker", columns="model", values="macro_f1")
        .round(3)
    )
    print(pivot.to_string())
    print(f"\nSaved: baseline_metrics.json + baseline_comparison.csv in {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    args = parser.parse_args()
    run_all(args.tickers)


if __name__ == "__main__":
    main()
