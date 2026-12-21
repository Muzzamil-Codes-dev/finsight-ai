"""Daily next-open simulations for the research dashboard.

The strategy and its benchmark start in cash. Each row reports the return
ending at that day's open, with the position held over that interval.
There is no assumed liquidation on the final observation.
"""

import numpy as np
import pandas as pd

SESSIONS = 252


def stats(r):
    """Report signed daily return quantiles and drawdowns from initial NAV."""
    r = np.asarray(r, dtype=float)
    equity = np.cumprod(1 + r)
    dd = equity / np.maximum.accumulate(np.maximum(equity, 1)) - 1
    tail = np.quantile(r, 0.05)
    std = r.std(ddof=1) if len(r) > 1 else 0
    return {
        "total": float(equity[-1] - 1),
        "cagr": float(equity[-1] ** (SESSIONS / len(r)) - 1),
        "sharpe": float(r.mean() / std * np.sqrt(SESSIONS)) if std > 1e-12 else 0.0,
        "volatility": float(std * np.sqrt(SESSIONS)),
        "drawdown": float(dd.min()),
        "var": float(tail),
        "es": float(r[r <= tail].mean()),
        "curve": equity.tolist(),
        "underwater": dd.tolist(),
    }


def _inputs(stocks, model):
    if not stocks:
        raise ValueError("No stocks in research snapshot")
    dates = pd.DatetimeIndex(next(iter(stocks.values()))["dates"])
    if len(dates) < 3 or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Need at least three distinct, ordered trading dates")
    prices, probabilities = [], []
    for stock in stocks.values():
        if not dates.equals(pd.DatetimeIndex(stock["dates"])):
            raise ValueError("Stock calendars differ")
        opens = np.asarray(stock["bars"], dtype=float)[:, 0]
        if (
            opens.shape != (len(dates),)
            or not np.isfinite(opens).all()
            or (opens <= 0).any()
        ):
            raise ValueError("Missing or invalid open prices")
        p = np.asarray(stock["models"][model]["prob"], dtype=float)
        if (
            p.shape != (len(dates), 3)
            or (p < 0).any()
            or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1, atol=2e-6, rtol=0)
        ):
            raise ValueError("Missing or invalid model probabilities")
        prices.append(opens)
        probabilities.append(p)
    return dates, np.column_stack(prices), np.stack(probabilities, axis=1)


def _rank_weights(scores):
    """Allocate two slots to each leg, sharing any ties at the cutoffs."""
    if scores.shape[1] < 4:
        raise ValueError("Need at least four stocks to rank")

    def top_two(values):
        cutoff = np.partition(values, -2, axis=1)[:, -2, None]
        better = values > cutoff
        tied = values == cutoff
        slots = 2 - better.sum(axis=1, keepdims=True)
        return better + tied * (slots / tied.sum(axis=1, keepdims=True))

    return (top_two(scores) - top_two(-scores)) / 4


def _execute(weights, returns, cost, borrow):
    """Rebalance drifted holdings to target fractions of post-fee wealth."""
    fee_rate = cost / 10000
    borrow_charge = -weights.clip(max=0).sum(axis=1) * borrow / 10000 / SESSIONS
    gross = 1 + (weights * returns).sum(axis=1) - borrow_charge
    if (gross <= 0).any():
        raise ValueError("Portfolio lost its entire value")

    # Drifted weights at the next open, relative to wealth after borrow.
    # Initial holdings are cash. Unchanged targets may still require trades.
    before = np.zeros_like(weights)
    before[1:] = weights[:-1] * (1 + returns[:-1]) / gross[:-1, None]

    # The trade itself costs money. Solve fee = rate * traded fraction
    # simultaneously for all sessions. With <= 2% fees and <= 1 gross
    # exposure, the fixed-point map contracts by at least a factor of 50.
    fee = np.zeros(len(weights))
    for _ in range(12):
        traded = np.abs(weights * (1 - fee[:, None]) - before).sum(axis=1)
        new_fee = traded * fee_rate
        if np.max(np.abs(new_fee - fee)) < 1e-14:
            fee = new_fee
            break
        fee = new_fee
    if (fee >= 1).any():
        raise ValueError("Rebalance costs exceed available equity")
    net = (1 - fee) * gross - 1
    return net, traded, fee + (1 - fee) * borrow_charge


def _excess_interval(excess):
    """Circular paired block bootstrap for annualised mean excess return."""
    n = len(excess)
    block = min(20, max(1, n // 2))
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(500, (n + block - 1) // block, 1))
    indices = (starts + np.arange(block)) % n
    samples = excess[indices.reshape(500, -1)[:, :n]].mean(axis=1) * SESSIONS
    return np.quantile(samples, [0.025, 0.975]).tolist()


def simulate(stocks, model, symbol, strategy, cost, borrow, threshold, months):
    dates, prices, probs = _inputs(stocks, model)
    # A close[t] forecast earns open[t+2] / open[t+1] - 1. Select exit
    # dates only after lagging so the first trade can use earlier signals.
    exits = dates[2:]
    start = dates[-1] - pd.DateOffset(months=months) if months else exits[0]
    selected = exits >= start
    returns = (prices[2:] / prices[1:-1] - 1)[selected]
    probs = probs[:-2][selected]
    if strategy == "rank":
        weights = _rank_weights(probs[:, :, 2] - probs[:, :, 0])
        benchmark = np.full_like(returns, 1 / len(stocks))
    else:
        index = list(stocks).index(symbol)
        p = probs[:, index]
        direction = np.where(p.max(axis=1) >= threshold, p.argmax(axis=1) - 1, 0)
        weights = np.zeros_like(returns)
        weights[:, index] = (
            direction if strategy == "short" else np.maximum(direction, 0)
        )
        benchmark = np.zeros_like(returns)
        benchmark[:, index] = 1

    r, turn, fees = _execute(weights, returns, cost, borrow)
    base = _execute(benchmark, returns, cost, borrow)[0]
    return {
        "dates": exits[selected].strftime("%Y-%m-%d").tolist(),
        "strategy": stats(r),
        "benchmark": stats(base),
        "turnover": float(turn.sum()),
        "cost": float(fees.sum()),
        "changes": int((turn > 1e-12).sum()),
        "interval": _excess_interval(r - base),
        "weights": weights.tolist(),
        "symbols": list(stocks),
    }
