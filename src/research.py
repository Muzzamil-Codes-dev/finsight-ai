"""Build the terminal's walk-forward research snapshot from local adjusted prices."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data.collect import load_raw
from src.data.features import add_features, add_labels, get_feature_columns
from src.evaluation.metrics import CLASS_IDS
from src.models.baselines import build_models, scale_frame

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "workspace.json"
IC_HORIZONS = (1, 5, 10)


def macro_f1(actual, predicted):
    """Keep a fixed denominator even if a fold or regime lacks a class."""
    return float(
        f1_score(actual, predicted, labels=CLASS_IDS, average="macro", zero_division=0)
    )


def reliability(probabilities, actual):
    """Top-class accuracy by confidence decile. Include 100% in the final bin."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == actual
    decile = np.minimum((confidence * 10).astype(int), 9)
    bins = []
    for i in np.unique(decile):
        selected = decile == i
        bins.append(
            {
                "lower": float(i / 10),
                "upper": float((i + 1) / 10),
                "count": int(selected.sum()),
                "confidence": float(confidence[selected].mean()),
                "accuracy": float(correct[selected].mean()),
            }
        )
    return bins


def diagnostics(scored):
    """Use only resolved labels. The multiclass Brier score ranges from 0 to 2."""
    actual = scored["actual"].to_numpy(dtype=int)
    probabilities = scored[CLASS_IDS].to_numpy()
    predicted = probabilities.argmax(axis=1)
    outcomes = np.eye(len(CLASS_IDS))[actual]

    def brier(forecast):
        return float(np.square(forecast - outcomes).sum(axis=1).mean())

    regimes = []
    for name in ("Low", "High"):
        selected = scored["regime"].to_numpy() == name
        if selected.any():
            regimes.append(
                {
                    "name": name,
                    "count": int(selected.sum()),
                    "f1": macro_f1(actual[selected], predicted[selected]),
                }
            )
    return {
        "regimes": regimes,
        "brier": brier(probabilities),
        "priorBrier": brier(np.stack(scored["prior"])),
        "calibration": reliability(probabilities, actual),
        "matrix": confusion_matrix(actual, predicted, labels=CLASS_IDS).tolist(),
        "f1": macro_f1(actual, predicted),
    }


def evaluate(frame, cfg, name):
    """Refit once per year using only targets resolved before its first session."""
    cols = get_feature_columns(frame)
    test = frame.loc[frame.index > pd.Timestamp(cfg.split.val_end)]
    if test.empty or not test.label_end.le(frame.index[-1]).any():
        raise ValueError("Need at least one resolved test target after validation")
    volatility = (
        frame["vol_20d"]
        if "vol_20d" in frame
        else frame.Close.pct_change().rolling(20).std()
    )

    outputs = []
    folds = []
    fold_dates = []
    for year, block in test.groupby(test.index.year):
        start = block.index[0]
        train = frame[(frame.index < start) & (frame.label_end < start)]
        if set(train.label) != set(CLASS_IDS):
            raise ValueError(f"Need all three training classes before {start.date()}")
        scaler = StandardScaler().fit(train[cols])
        model = build_models(cfg)[name]
        if name != "logistic_regression":
            model.set_params(n_jobs=2)
        model.fit(scale_frame(train, scaler, cols), train.label)
        # Parallel tree reductions can differ in their last bits. Stabilise
        # ties before both the scoring pass and the chart export.
        probabilities = model.predict_proba(scale_frame(block, scaler, cols)).round(12)
        output = pd.DataFrame(probabilities, index=block.index, columns=model.classes_)

        # Both references are frozen at the start of this fold. A later year's
        # volatility and class balance must not change an earlier diagnosis.
        prior = train.label.value_counts(normalize=True).loc[CLASS_IDS].to_numpy()
        output["prior"] = [prior] * len(block)
        cutoff = volatility.loc[train.index].median()
        output["regime"] = np.where(volatility.loc[block.index] > cutoff, "High", "Low")
        output["actual"] = block.label.where(block.label_end.le(frame.index[-1]))
        outputs.append(output)
        known = output.dropna(subset=["actual"])
        if not known.empty:
            folds.append(
                [
                    int(year),
                    len(train),
                    len(known),
                    macro_f1(known.actual, known[CLASS_IDS].to_numpy().argmax(1)),
                ]
            )
            fold_dates.append(
                {
                    "year": int(year),
                    "trainStart": train.index[0].date().isoformat(),
                    "trainEnd": train.index[-1].date().isoformat(),
                    "labelEnd": train.label_end.max().date().isoformat(),
                    "testStart": start.date().isoformat(),
                    "testEnd": known.index[-1].date().isoformat(),
                }
            )

    out = pd.concat(outputs)
    # Report the last fitted model's relative feature weights separately from
    # the aggregated out-of-sample scores.
    importance = (
        np.abs(model.coef_).mean(axis=0)
        if hasattr(model, "coef_")
        else model.feature_importances_
    )
    return dict(
        prob=out[CLASS_IDS].to_numpy().tolist(),
        folds=folds,
        foldDates=fold_dates,
        weights=dict(zip(cols, (importance / max(importance.sum(), 1e-12)).tolist())),
        **diagnostics(out.dropna(subset=["actual"])),
    )


def feature_ic(test, cols):
    """Time-series Spearman IC for each stock, never a cross-sectional rank."""
    result = {name: [] for name in cols}
    for horizon in IC_HORIZONS:
        # Rerank on each horizon's available dates, excluding the unresolved tail.
        future = test.Close.shift(-horizon).div(test.Close).sub(1).dropna()
        ranks = test.loc[future.index, cols].rank()
        correlations = ranks.corrwith(future.rank()) if len(future) > 1 else {}
        for name in cols:
            value = correlations.get(name)
            result[name].append(float(value) if pd.notna(value) else None)
    return result


def build():
    cfg = load_config()
    stocks = {}
    for symbol in cfg.data.tickers:
        raw = load_raw(symbol)
        if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
            raise ValueError(symbol + " needs unique ordered dates")
        frame = add_labels(add_features(raw, cfg), cfg)
        cols = get_feature_columns(frame)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
        test = frame[frame.index > pd.Timestamp(cfg.split.val_end)]
        if not test.index.equals(
            raw.index[raw.index > pd.Timestamp(cfg.split.val_end)]
        ):
            raise ValueError(symbol + " has incomplete test features")
        bars = test[["Open", "High", "Low", "Close", "Volume"]].round(5).values.tolist()
        ic = feature_ic(test, cols)
        stocks[symbol] = {
            "dates": test.index.strftime("%Y-%m-%d").tolist(),
            "bars": bars,
            "factors": {k: [float(test[k].iloc[-1]), ic[k][1]] for k in cols},
            "ic": ic,
            "models": {name: evaluate(frame, cfg, name) for name in build_models(cfg)},
        }
        print(symbol, "ready", flush=True)
    if len({tuple(s["dates"]) for s in stocks.values()}) != 1:
        raise ValueError("Align calendars before comparing stocks")
    temp = FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(stocks, allow_nan=False))
    temp.replace(FILE)


if __name__ == "__main__":
    build()
