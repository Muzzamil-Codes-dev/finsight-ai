"""Strategies share a formation period and the execution engine."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.tsa.stattools import coint
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from src.simulation import _execute, _excess_interval, _rank_weights, stats

EXTRA = ["KO", "PEP", "XOM", "CVX", "V", "MA"]
RAW = Path(__file__).resolve().parents[1] / "data/raw"
N = 252


def pairs(a, b, entry):
    y, x = np.log(a), np.log(b)
    beta, alpha = np.polyfit(x[:N], y[:N], 1)
    spread = y - alpha - beta * x
    z = (spread - spread[:N].mean()) / spread[:N].std()
    position = 0
    signals = []
    for v in z[N:]:
        if position and position * v >= 0:
            position = 0
        if abs(v) >= entry:
            position = -np.sign(v)
        signals.append(position)
    weights = np.outer(signals, [1, -beta]) / (1 + abs(beta))
    return (
        weights,
        z[N:],
        {"Hedge ratio": beta, "Cointegration p": coint(y[:N], x[:N], maxlag=5)[1]},
    )


def optimise(returns, method):
    cov = np.cov(returns.T) * 252
    initial = np.ones(len(cov)) / len(cov)

    def loss(w):
        variance = w @ cov @ w
        if method == "variance":
            return variance
        contributions = w * (cov @ w) / variance
        return np.sum((contributions - initial) ** 2)

    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * len(cov),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        tol=1e-10,
    )
    if not result.success:
        raise ValueError("Optimisation failed")
    return result.x


def prices(stocks):
    dates = pd.DatetimeIndex(next(iter(stocks.values()))["dates"])
    frames = {
        s: pd.DataFrame(v["bars"], index=dates).iloc[:, [0, 3]].values
        for s, v in stocks.items()
    }
    for s in EXTRA:
        path = RAW / (s + ".csv")
        if path.exists():
            df = pd.read_csv(path, index_col="Date", parse_dates=True).reindex(dates)[
                ["Open", "Close"]
            ]
            if not df.isna().any().any():
                frames[s] = df.values
    return dates, frames


def eligibility(dates, symbols):
    path = RAW / "membership.csv"
    if not path.exists():
        return np.ones((len(dates), len(symbols)), bool), False
    df = (
        pd.read_csv(path, index_col="Date", parse_dates=True)
        .reindex(columns=symbols, index=dates, method=None)
        .ffill()
        .fillna(0)
    )
    if not df.isin([0, 1]).all().all() or (df.sum(axis=1) < 4).any().item():
        raise ValueError("Membership needs 4+ active stocks on every session")
    return df.values.astype(bool), True


def volatility(r):
    fit = arch_model(r[: N - 1] * 100, mean="Zero", rescale=False).fit(disp="off")
    if fit.convergence_flag:
        raise ValueError("GARCH fit did not converge")
    omega, a, b = fit.params
    var = fit.conditional_volatility[-1] ** 2
    out = []
    for x in r[N - 2 :]:
        var = omega + a * (100 * x) ** 2 + b * var
        out.append(np.sqrt(var * 252))
    return np.array(out[1:])


def regimes(r):
    X = r * 100
    fit = GaussianHMM(n_components=2, n_iter=150, random_state=42).fit(X[: N - 1, None])
    means = fit.means_.ravel()
    sigma = np.sqrt(fit.covars_.ravel())
    prob = fit.startprob_
    out = []
    for v in X:
        post = prob * norm.pdf(v, means, sigma)
        post /= post.sum()
        out.append(post[sigma.argmax()])
        prob = post @ fit.transmat_
    return np.array(out[N - 1 :])


def study(stocks, kind, first, second, cost, level, model):
    dates, frames = prices(stocks)
    if first not in frames or second not in frames or first == second:
        raise ValueError("Select two distinct stocks")
    if len(dates) < N + 25:
        raise ValueError("Need more than one year of prices")
    syms = list(frames)
    if kind == "pairs":
        syms = [first, second]
    if kind in ["garch", "regime"]:
        syms = [first]
    if kind == "blend":
        syms = list(stocks)
    opens, close = np.stack([frames[s] for s in syms], axis=1).transpose(2, 0, 1)
    returns = close[1:] / close[:-1] - 1
    size = len(syms)
    base = np.ones_like(close[N:]) / size
    info = {}
    dated = False
    if kind == "pairs":
        w, indicator, info = pairs(*close.T, level)
    elif kind in ["variance", "parity"]:
        weights = optimise(returns[: N - 1], kind)
        w = base * size * weights
        indicator = np.full(len(w), weights.max())
        info = {
            "Largest weight": weights.max(),
            "Effective holdings": 1 / (weights @ weights),
        }
    elif kind in ["momentum", "reversal", "blend"]:
        mask, dated = eligibility(dates, syms)
        active = mask[N:]
        base = active / active.sum(axis=1, keepdims=True)
        score = close[N - 21 : -21] / close[:-N] - 1
        if kind == "reversal":
            score = 1 - close[N:] / close[N - 5 : -5]
        if kind == "blend":
            prob = np.array(
                [stocks[s]["models"][model]["prob"] for s in syms]
            ).transpose(1, 0, 2)[N:]

            def ranks(x):
                return pd.DataFrame(x).where(active).rank(axis=1, pct=True).values

            score = (ranks(score) + ranks(prob[:, :, 2] - prob[:, :, 0])) / 2
        w = np.zeros_like(score)
        for i, row in enumerate(active):
            w[i, row] = _rank_weights(score[i, row][None, :])[0]
        indicator = (np.where(active, score, 0) * w).sum(axis=1)
    elif kind == "garch":
        indicator = volatility(returns[:, 0])
        w = np.minimum(1, level / np.maximum(indicator, 0.001))[:, None]
    else:
        indicator = regimes(returns[:, 0])
        w = (indicator < level)[:, None].astype(float)
    realised = opens[N + 2 :] / opens[N + 1 : -1] - 1
    net, turn, _ = _execute(w[:-2], realised, cost, 100)
    ref = _execute(base[:-2], realised, cost, 100)[0]
    sensitivity = [
        stats(_execute(w[:-2], realised, c, 100)[0])["total"] for c in [0, 10, 25, 50]
    ]
    return dict(
        symbols=syms,
        dated=dated,
        formation=str(dates[N - 1].date()),
        dates=dates[N + 2 :].strftime("%Y-%m-%d").tolist(),
        decisions=dates[N:-2].strftime("%Y-%m-%d").tolist(),
        indicator=indicator[:-2].tolist(),
        weights=w[:-2].tolist(),
        traded=turn.tolist(),
        net=net.tolist(),
        info=info,
        strategy=stats(net),
        benchmark=stats(ref),
        sensitivity=sensitivity,
        interval=_excess_interval(net - ref),
    )
