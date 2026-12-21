"""Rebuild the frozen study shown in Experiments. See docs/investigation.md."""

import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor, LGBMRanker, LGBMClassifier
from src.config import load_config
from src.data.collect import load_raw
from src.data.features import add_features, get_feature_columns
from src.simulation import _rank_weights

RULES = ["Momentum", "Reversal"]
POINT = ["Elastic Net", "LightGBM", "LambdaRank", "LSTM", "TCN"]
PARAMS = dict(
    n_estimators=75,
    num_leaves=12,
    learning_rate=0.05,
    random_state=42,
    n_jobs=2,
    verbosity=-1,
)
SESSIONS = 252 / 5


def panel():
    cfg = load_config()
    raw = [load_raw(s) for s in cfg.data.tickers]
    dates = raw[0].index
    if (
        not dates.is_unique
        or not dates.is_monotonic_increasing
        or not all(d.index.equals(dates) for d in raw)
    ):
        raise ValueError("Need aligned trading sessions")
    frames = [add_features(d, cfg) for d in raw]
    features = get_feature_columns(frames[0])
    x = np.stack([d[features].values for d in frames], axis=1)
    opens = np.column_stack([d.Open for d in raw])
    closes = np.column_stack([d.Close for d in raw])
    y = np.full_like(opens, np.nan)
    y[:-6] = opens[6:] / opens[1:-5] - 1
    if not np.isfinite(x[60:]).all():
        raise ValueError("Incomplete features")
    return dates, x, y, closes


def folds(dates):
    decisions = np.arange(dates.searchsorted("2024-01-01"), len(dates) - 6, 5)
    for year in np.unique(dates[decisions].year):
        split = dates.searchsorted(f"{year}-01-01")
        previous = dates.searchsorted(f"{year - 1}-01-01")
        train = np.arange(90, split - 6)
        yield (
            train,
            train[train + 6 < previous],
            train[train >= previous],
            decisions[dates[decisions].year == year],
        )


def fit(x, y, train, early, cal, test):
    n = x.shape[-1]
    flat = lambda idx: x[idx].reshape(-1, n)
    scale = StandardScaler().fit(flat(train))
    scaled = scale.transform(x.reshape(-1, n)).reshape(x.shape)
    a, b = scale.transform(flat(train)), scale.transform(flat(test))
    target = y[train].ravel()
    shape = y[test].shape

    def pred(model):
        return model.fit(a, target).predict(b).reshape(shape)

    scores = {
        "Elastic Net": pred(ElasticNet(alpha=0.0001, l1_ratio=0.5)),
        "LightGBM": pred(LGBMRegressor(**PARAMS)),
    }
    relevance = rankdata(y[train], axis=1, method="ordinal").astype(int) - 1
    ranker = LGBMRanker(**PARAMS).fit(
        a, relevance.ravel(), group=[shape[1]] * len(train)
    )
    scores["LambdaRank"] = ranker.predict(b).reshape(shape)
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "inputs.npz"
        predictions = Path(folder) / "predictions.npz"
        np.savez(inputs, x=scaled, y=y, train=train, test=test)
        subprocess.run(
            [sys.executable, "-m", "src.sequence_study", str(inputs), str(predictions)],
            check=True,
            timeout=300,
        )
        with np.load(predictions) as result:
            scores.update(result)

    quant = np.stack(
        [
            pred(LGBMRegressor(**PARAMS, objective="quantile", alpha=q))
            for q in [0.1, 0.5, 0.9]
        ]
    )
    lo, scores["Median"], hi = np.sort(quant, axis=0)
    labels = np.where(y > 0.01, 2, np.where(y < -0.01, 0, 1))
    clf = LGBMClassifier(**PARAMS).fit(flat(early), labels[early].ravel())
    logits = lambda idx: clf.predict(flat(idx), raw_score=True)
    calibrator = LogisticRegression(max_iter=500).fit(logits(cal), labels[cal].ravel())
    raw = clf.predict_proba(flat(test))
    calibrated = calibrator.predict_proba(logits(test))
    prior = np.bincount(labels[early].ravel()) / labels[early].size
    observed = np.eye(3)[labels[test].ravel()]
    diagnostics = {
        k: np.square(p - observed).sum(axis=1).mean()
        for k, p in [("raw", raw), ("calibrated", calibrated), ("prior", prior)]
    }
    diagnostics.update(
        coverage=np.mean((lo <= y[test]) & (y[test] <= hi)), width=(hi - lo).mean()
    )
    for k, p in [("Raw classifier", raw), ("Calibrated", calibrated)]:
        scores[k] = (p[:, 2] - p[:, 0]).reshape(shape)
    scores["Ensemble"] = np.mean(
        [rankdata(scores[k], axis=1) for k in POINT + ["Calibrated"]], axis=0
    )
    return scores, diagnostics


def trade(target, r, cost):
    # Drift weights across each five-open holding interval before trading again.
    borrowing = -target.clip(max=0).sum(axis=1) * 0.01 / SESSIONS
    gross = 1 + (target * r).sum(axis=1) - borrowing
    if min(gross) <= 0:
        raise ValueError("Insolvent portfolio")
    pre = np.zeros_like(target)
    pre[1:] = target[:-1] * (1 + r[:-1]) / gross[:-1, None]
    fees = np.zeros(len(target))
    for _ in range(12):
        turn = np.abs(target * (1 - fees[:, None]) - pre).sum(axis=1)
        fees = turn * cost / 10000
    return gross * (1 - fees) - 1, turn


def comparisons(net):
    n = len(next(iter(net.values())))
    starts = np.random.default_rng(42).integers(n, size=(5000, (n + 3) // 4, 1))
    idx = ((starts + np.arange(4)) % n).reshape(5000, -1)[:, :n]
    tests = []
    for k in net:
        for rule in RULES:
            if k in RULES:
                continue
            spread = (net[k] - net[rule]) * SESSIONS
            delta = spread.mean()
            samples = spread[idx].mean(axis=1)
            p = (1 + np.sum(np.abs(samples - delta) >= abs(delta))) / 5001
            tests.append(
                dict(
                    method=k,
                    rule=rule,
                    delta=delta,
                    interval=np.quantile(samples, [0.025, 0.975]).tolist(),
                    p=p,
                )
            )
    adjusted = 0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        adjusted = max(adjusted, min(1, t["p"] * (len(tests) - i)))
        t["adjusted"] = adjusted
    return tests


def build():
    dates, x, y, close = panel()
    batches = []
    diagnostics = []
    indices = []
    for train, early, cal, test in folds(dates):
        print("Fitting", dates[test[0]], flush=True)
        scores, diag = fit(x, y, train, early, cal, test)
        scores["Momentum"] = close[test - 21] / close[test - 252] - 1
        scores["Reversal"] = 1 - close[test] / close[test - 5]
        batches.append(scores)
        indices.extend(test)
        diagnostics.append(dict(year=int(dates[test[0]].year), n=len(test), **diag))
    idx = np.array(indices)
    net = {}
    rows = {}
    actual = y[idx]

    def ranks(a):
        z = rankdata(a, axis=1) - 4
        return z / np.maximum(1e-12, np.linalg.norm(z, axis=1, keepdims=True))

    for k in batches[0]:
        signal = np.concatenate([s[k] for s in batches])
        target = _rank_weights(signal)
        r, turn = trade(target, actual, 10)
        net[k] = r
        curve = np.cumprod(1 + r)
        rows[k] = dict(
            total=curve[-1] - 1,
            curve=curve.tolist(),
            turnover=turn.mean(),
            ic=np.mean(np.sum(ranks(signal) * ranks(actual), axis=1)),
            sharpe=r.mean() / r.std(ddof=1) * np.sqrt(SESSIONS),
            drawdown=(curve / np.maximum.accumulate(np.maximum(1, curve)) - 1).min(),
            costs=[
                np.prod(1 + trade(target, actual, c)[0]) - 1 for c in [0, 10, 25, 50]
            ],
        )
    result = dict(
        dates=dates[idx + 6].strftime("%Y-%m-%d").tolist(),
        start=str(dates[idx[0] + 1].date()),
        rows=rows,
        tests=comparisons(net),
        diagnostics=diagnostics,
    )
    out = Path(__file__).resolve().parents[1] / "web/study.json"
    out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    build()
