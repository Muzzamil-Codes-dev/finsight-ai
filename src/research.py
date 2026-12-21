"""Build the terminal's point-in-time research snapshot from local adjusted prices."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from src.config import load_config
from src.data.collect import load_raw
from src.data.features import add_features, add_labels, get_feature_columns
from src.models.baselines import build_models

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "workspace.json"


def evaluate(frame, cfg, name):
    cols = get_feature_columns(frame)
    outputs = []
    folds = []
    for year, block in frame.loc[frame.index > pd.Timestamp(cfg.split.val_end)].groupby(
        lambda d: d.year
    ):
        train = frame[frame.label_end < block.index.min()]
        scaler = StandardScaler().fit(train[cols])
        model = build_models(cfg)[name]
        if name != "logistic_regression":
            model.set_params(n_jobs=2)

        def features(df):
            return pd.DataFrame(
                scaler.transform(df[cols]), columns=cols, index=df.index
            )

        model.fit(features(train), train.label)
        prob = pd.DataFrame(
            model.predict_proba(features(block)),
            index=block.index,
            columns=["down", "flat", "up"],
        )
        outputs.append(prob)
        known = block.label_end.notna()
        if known.any():
            folds.append(
                [
                    year,
                    len(train),
                    int(known.sum()),
                    f1_score(
                        block.label[known],
                        prob[known].values.argmax(1),
                        labels=[0, 1, 2],
                        average="macro",
                        zero_division=0,
                    ),
                ]
            )
    p = pd.concat(outputs)
    obs = frame.loc[p.index].dropna(subset=["label_end"])
    pred = p.loc[obs.index].values.argmax(1)
    importance = (
        np.abs(model.coef_).mean(axis=0)
        if hasattr(model, "coef_")
        else model.feature_importances_
    )
    return dict(
        prob=p.round(6).values.tolist(),
        folds=folds,
        weights=dict(zip(cols, (importance / max(importance.sum(), 1e-12)).tolist())),
        matrix=confusion_matrix(obs.label, pred, labels=[0, 1, 2]).tolist(),
        f1=f1_score(
            obs.label, pred, labels=[0, 1, 2], average="macro", zero_division=0
        ),
    )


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
        stocks[symbol] = dict(
            dates=test.index.strftime("%Y-%m-%d").tolist(),
            bars=bars,
            factors={
                k: [
                    float(test[k].iloc[-1]),
                    float(test[k].corr(test.future_return, method="spearman")),
                ]
                for k in cols
            },
            models={name: evaluate(frame, cfg, name) for name in build_models(cfg)},
        )
        print(symbol, "ready", flush=True)
    if len({tuple(s["dates"]) for s in stocks.values()}) != 1:
        raise ValueError("Align calendars before comparing stocks")
    temp = FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(stocks, allow_nan=False))
    temp.replace(FILE)


if __name__ == "__main__":
    build()
