import numpy as np
import pandas as pd
from src import strategies as s


def test_future_price_cannot_change_past_positions():
    x, y = np.exp(np.random.default_rng(3).normal(0, 0.01, (2, 340)).cumsum(axis=1))
    changed = x.copy()
    changed[-10:] *= 1.5
    w, z, _ = s.pairs(x, y, 1.5)
    w2, z2, _ = s.pairs(changed, y, 1.5)
    np.testing.assert_allclose(w[:-10], w2[:-10])
    np.testing.assert_allclose(z[:-10], z2[:-10])
    assert np.max(np.abs(w).sum(axis=1)) <= 1.00001


def test_optimisation_constraints():
    r = np.random.default_rng(6).normal(0, 0.01, (252, 6))
    for name in ["variance", "parity"]:
        w = s.optimise(r, name)
        assert min(w) >= 0 and np.isclose(w.sum(), 1)


def test_membership_is_forward_only(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "RAW", tmp_path)
    (tmp_path / "membership.csv").write_text(
        "Date,A,B,C,D,E\n2025-01-01,1,1,1,1,0\n2025-01-03,1,1,1,0,1\n"
    )
    mask, dated = s.eligibility(pd.date_range("2025-01-01", periods=3), list("ABCDE"))
    assert dated and mask[:, 4].tolist() == [False, False, True]
