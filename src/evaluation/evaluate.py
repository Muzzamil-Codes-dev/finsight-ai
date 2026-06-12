"""Model evaluation, comparison, and the research-question test for FinSight AI.

This module ties the project's results together:

  1. COMPARISON TABLE — pools every model's saved test metrics (the three
     baselines from baseline_metrics.json and the LSTM/GRU/Transformer from
     dl_metrics.json) into one tidy table and a macro-F1 bar chart.

  2. SENTIMENT ABLATION — the controlled experiment that answers the research
     question: "Does combining financial sentiment with technical indicators
     improve short-term movement prediction over price-only models?" For each
     ticker it trains the same baselines twice — on price-only features and on
     price+sentiment features — under an identical time split, and reports the
     macro-F1 delta.

  3. CONFUSION MATRICES — saved for the best model per ticker, so the report
     can show *how* models fail (e.g. collapsing UP/SIDEWAYS).

All outputs land in results/. Run from the project root:
    python -m src.evaluation.evaluate
"""

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from src.config import absolute_path, load_config
from src.data.features import (
    LABEL_NAMES,
    get_feature_columns,
    load_processed,
)
from src.evaluation.metrics import classification_metrics
from src.models.baselines import build_models, scale_frame
from src.models.common import time_split

CLASS_ORDER = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]  # DOWN, SIDEWAYS, UP


# ---------------------------------------------------------------------------
# 1. Pool every model's saved test metrics
# ---------------------------------------------------------------------------

def _flatten(metrics_file: str, split: str = "test") -> list[dict]:
    """Turn a nested {ticker: {model: {split: metrics}}} file into flat rows."""
    path = absolute_path("results") / metrics_file
    if not path.exists():
        print(f"  (skipping {metrics_file} — not found; run that model first)")
        return []
    data = json.loads(path.read_text())
    rows = []
    for ticker, models in data.items():
        for model, splits in models.items():
            if split not in splits:
                continue
            m = splits[split]
            rows.append(
                {
                    "ticker": ticker,
                    "model": model,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "directional_accuracy": m["directional_accuracy"],
                }
            )
    return rows


def build_comparison_table(cfg) -> pd.DataFrame:
    """Pool baseline + deep-learning test metrics into one table + a bar chart."""
    results_dir = absolute_path("results")
    rows = _flatten("baseline_metrics.json") + _flatten("dl_metrics.json")
    if not rows:
        raise SystemExit("No metrics found — train some models first (steps 4-7).")

    table = pd.DataFrame(rows).sort_values(["ticker", "macro_f1"], ascending=[True, False])
    table.to_csv(results_dir / "model_comparison.csv", index=False)

    pivot = table.pivot(index="ticker", columns="model", values="macro_f1").round(3)
    print("Test macro-F1 — all models (price-only features):")
    print(pivot.to_string())
    print(f"\nMean macro-F1 by model:\n{pivot.mean().round(3).sort_values(ascending=False).to_string()}")

    # Grouped bar chart of macro-F1 by ticker and model.
    ax = pivot.plot(kind="bar", figsize=(11, 6))
    ax.set_ylabel("Test macro-F1")
    ax.set_title("FinSight AI — model comparison (price-only)")
    ax.axhline(1 / 3, color="grey", ls="--", lw=1, label="random (0.33)")
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(results_dir / "model_comparison.png", dpi=130)
    plt.close()
    return table


# ---------------------------------------------------------------------------
# 2. Sentiment ablation — the research-question experiment
# ---------------------------------------------------------------------------

def _train_eval(df: pd.DataFrame, feature_cols: list[str], cfg) -> dict:
    """Train every baseline on `feature_cols`; return {model: test_macro_f1}."""
    train, _, test = time_split(df, cfg)
    scaler = StandardScaler().fit(train[feature_cols])
    X_train = scale_frame(train, scaler, feature_cols)
    y_train = train["label"].to_numpy()

    scores = {}
    for name, model in build_models(cfg).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(scale_frame(test, scaler, feature_cols))
        scores[name] = classification_metrics(test["label"].to_numpy(), y_pred)["macro_f1"]
    return scores


def sentiment_ablation(cfg) -> pd.DataFrame:
    """Price-only vs price+sentiment, same models and split, per ticker."""
    processed_dir = absolute_path(cfg.data.processed_dir)
    rows = []
    for ticker in cfg.data.tickers:
        price_df = load_processed(ticker)
        sent_path = processed_dir / f"{ticker}_sentiment.csv"
        if not sent_path.exists():
            print(f"  (skipping {ticker} — run step 8 to build {ticker}_sentiment.csv)")
            continue
        sent_df = pd.read_csv(sent_path, index_col="Date", parse_dates=True)

        price_cols = get_feature_columns(price_df)
        sent_cols = get_feature_columns(sent_df)  # price features + sentiment features

        price_scores = _train_eval(price_df, price_cols, cfg)
        sent_scores = _train_eval(sent_df, sent_cols, cfg)

        for model in price_scores:
            rows.append(
                {
                    "ticker": ticker,
                    "model": model,
                    "price_only_f1": round(price_scores[model], 4),
                    "price_sentiment_f1": round(sent_scores[model], 4),
                    "delta": round(sent_scores[model] - price_scores[model], 4),
                }
            )

    ablation = pd.DataFrame(rows)
    if ablation.empty:
        return ablation

    ablation.to_csv(absolute_path("results") / "sentiment_ablation.csv", index=False)

    print("\nResearch question — price-only vs price+sentiment (test macro-F1):")
    print(ablation.to_string(index=False))
    mean_delta = ablation["delta"].mean()
    wins = int((ablation["delta"] > 0).sum())
    print(
        f"\nSentiment improved {wins}/{len(ablation)} ticker-model combos; "
        f"mean delta = {mean_delta:+.4f} macro-F1."
    )
    verdict = (
        "On this (sample) news feed, sentiment did NOT systematically help — "
        "expected, since the historical headlines are a non-leaking sample. "
        "With a real dated news API the same experiment becomes meaningful."
        if mean_delta <= 0.005
        else "Sentiment gave a small average improvement on this feed."
    )
    print(verdict)
    return ablation


# ---------------------------------------------------------------------------
# 3. Confusion matrix for the best model per ticker
# ---------------------------------------------------------------------------

def plot_confusion_matrices(cfg) -> None:
    """Save a confusion-matrix grid using the best model per ticker."""
    baseline_path = absolute_path("results") / "baseline_metrics.json"
    dl_path = absolute_path("results") / "dl_metrics.json"
    all_data = {}
    for p in (baseline_path, dl_path):
        if p.exists():
            for ticker, models in json.loads(p.read_text()).items():
                all_data.setdefault(ticker, {}).update(models)

    tickers = list(all_data)
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, ticker in zip(axes.ravel(), tickers):
        # Pick the model with the highest test macro-F1 for this ticker.
        best_model = max(
            all_data[ticker], key=lambda m: all_data[ticker][m]["test"]["macro_f1"]
        )
        cm = np.array(all_data[ticker][best_model]["test"]["confusion_matrix"])
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{ticker} — {best_model}\n(macro-F1 {all_data[ticker][best_model]['test']['macro_f1']:.3f})", fontsize=9)
        ax.set_xticks(range(3), CLASS_ORDER, fontsize=8)
        ax.set_yticks(range(3), CLASS_ORDER, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)

    fig.suptitle("Confusion matrices — best model per ticker (test set)", fontsize=12)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="row-normalised")
    plt.savefig(absolute_path("results") / "confusion_matrices.png", dpi=130)
    plt.close()
    print(f"\nSaved confusion_matrices.png for {len(tickers)} tickers.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare FinSight AI models")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip the sentiment experiment")
    args = parser.parse_args()

    cfg = load_config()
    build_comparison_table(cfg)
    plot_confusion_matrices(cfg)
    if not args.skip_ablation:
        sentiment_ablation(cfg)

    print(f"\nAll evaluation artifacts saved to {absolute_path('results')}")


if __name__ == "__main__":
    main()
