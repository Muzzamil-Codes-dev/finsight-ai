import numpy as np
import pandas as pd
from src.investigation import folds, comparisons, trade


def test_each_label_resolves_before_its_fold_and_trades_align():
    dates = pd.bdate_range("2015-01-01", "2026-12-18")
    positions = []
    for train, early, cal, test in folds(dates):
        assert train.max() + 6 < test.min()
        assert early.max() + 6 < cal.min()
        assert cal.max() + 6 < test.min()
        positions.extend(test)
    assert positions[-1] + 6 < len(dates)
    assert (np.diff(positions) == 5).all()


def test_borrow_and_entry_paid_once_per_period():
    w = np.array([[0.5, -0.5], [0.5, -0.5]])
    net, turn = trade(w, np.zeros_like(w), 10)
    assert np.isclose(net[0], (1 - 0.5 * 0.01 * 5 / 252) / 1.001 - 1)
    assert 0 < turn[1] < turn[0]
    assert net[0] < net[1] < 0


def test_null_spread_and_adjustment():
    r = np.zeros(60)
    tests = comparisons({"Momentum": r, "Reversal": r, "Ensemble": r})
    assert len(tests) == 2
    assert all(v["adjusted"] == 1 and v["interval"] == [0, 0] for v in tests)
