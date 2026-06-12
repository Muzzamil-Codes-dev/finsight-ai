"""Explainability for FinSight AI — which features drive the predictions?

Uses SHAP (SHapley Additive exPlanations) on the saved LightGBM model for a
ticker. Tree SHAP is exact and fast, and tells us, per feature, how much it
pushes the model toward each class. We summarise to a global ranking (mean
absolute SHAP across the test set and across the three classes) and save a
bar chart.

Why this matters: a finance model that "works" for unexplainable reasons is a
red flag. SHAP lets us check the model leans on sensible signals (momentum,
RSI, volatility) rather than noise.

Run from the project root:
    python -m src.evaluation.explain                 # default ticker (first in config)
    python -m src.evaluation.explain --ticker NVDA
"""

import argparse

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


def explain_ticker(ticker: str, cfg) -> pd.DataFrame:
    """Compute global SHAP feature importance for a ticker's LightGBM model."""
    import shap

    models_dir = absolute_path(cfg.models.output_dir)
    model_path = models_dir / f"{ticker}_lightgbm.joblib"
    scaler_path = models_dir / f"{ticker}_scaler.joblib"
    if not model_path.exists():
        raise SystemExit(f"{model_path.name} not found — run `python -m src.models.baselines` first.")

    model = joblib.load(model_path)
    bundle = joblib.load(scaler_path)
    scaler, feature_cols = bundle["scaler"], bundle["features"]

    # Explain on the held-out test split (what we actually care about).
    _, _, test = time_split(load_processed(ticker), cfg)
    X_test = scale_frame(test, scaler, feature_cols)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Multiclass returns either a list (one array per class) or a 3-D array
    # (samples, features, classes). Reduce both to mean |SHAP| per feature.
    if isinstance(shap_values, list):
        abs_mean = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        abs_mean = np.abs(shap_values).mean(axis=(0, 2))

    importance = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": abs_mean})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    results_dir = absolute_path("results")
    importance.to_csv(results_dir / f"shap_importance_{ticker}.csv", index=False)

    top = importance.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["mean_abs_shap"], color="#3b7dd8")
    plt.xlabel("Mean |SHAP value| (impact on prediction)")
    plt.title(f"FinSight AI — top features for {ticker} (LightGBM)")
    plt.tight_layout()
    plt.savefig(results_dir / f"shap_importance_{ticker}.png", dpi=130)
    plt.close()

    print(f"[{ticker}] top 8 features by mean |SHAP|:")
    print(importance.head(8).to_string(index=False))
    print(f"Saved shap_importance_{ticker}.csv + .png")
    return importance


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="SHAP feature importance for FinSight AI")
    parser.add_argument("--ticker", default=cfg.data.tickers[0], help="Ticker to explain")
    parser.add_argument("--all", action="store_true", help="Explain every config ticker")
    args = parser.parse_args()

    tickers = cfg.data.tickers if args.all else [args.ticker]
    for ticker in tickers:
        explain_ticker(ticker, cfg)


if __name__ == "__main__":
    main()
