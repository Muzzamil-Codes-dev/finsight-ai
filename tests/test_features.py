"""Unit tests for feature engineering and labelling.

These guard the two failure modes that silently invalidate the whole
project: mislabelled targets and look-ahead leakage in features.
Run with:  python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.features import (
    LABEL_MAP,
    add_features,
    add_labels,
    get_feature_columns,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def fake_ohlcv():
    """A 300-day random-walk OHLCV frame — enough for every indicator warm-up."""
    rng = np.random.default_rng(42)
    n = 300
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.01, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        },
        index=pd.Index(dates, name="Date"),
    )


def test_labels_match_thresholds(cfg, fake_ohlcv):
    """Every label must agree with its own future_return and the thresholds."""
    df = add_labels(fake_ohlcv, cfg).dropna()

    up = df["label"] == LABEL_MAP["UP"]
    down = df["label"] == LABEL_MAP["DOWN"]
    sideways = df["label"] == LABEL_MAP["SIDEWAYS"]

    assert (df.loc[up, "future_return"] > cfg.labels.up_threshold).all()
    assert (df.loc[down, "future_return"] < cfg.labels.down_threshold).all()
    assert df.loc[sideways, "future_return"].between(
        cfg.labels.down_threshold, cfg.labels.up_threshold
    ).all()


def test_future_return_uses_future_close(cfg, fake_ohlcv):
    """future_return at day t must equal Close[t+h]/Close[t] - 1 exactly."""
    h = cfg.labels.horizon_days
    df = add_labels(fake_ohlcv, cfg)
    t = 50  # arbitrary row well inside the frame
    expected = fake_ohlcv["Close"].iloc[t + h] / fake_ohlcv["Close"].iloc[t] - 1
    assert df["future_return"].iloc[t] == pytest.approx(expected)


def test_last_horizon_rows_unlabelled(cfg, fake_ohlcv):
    """The final `horizon` rows have no future price -> future_return is NaN."""
    h = cfg.labels.horizon_days
    df = add_labels(fake_ohlcv, cfg)
    assert df["future_return"].tail(h).isna().all()
    assert df["future_return"].iloc[:-h].notna().all()


def test_features_have_no_lookahead(cfg, fake_ohlcv):
    """Truncating the future must not change past feature values.

    Features computed on the first 200 days must be identical to the same
    rows computed on all 300 days. If any feature peeked ahead, they would
    differ.
    """
    full = add_features(fake_ohlcv, cfg)
    truncated = add_features(fake_ohlcv.iloc[:200], cfg)

    cols = get_feature_columns(full)
    pd.testing.assert_frame_equal(
        full[cols].iloc[:200], truncated[cols], check_exact=False, atol=1e-12
    )


def test_feature_values_are_sane(cfg, fake_ohlcv):
    """Spot-check indicator ranges on clean random-walk data."""
    df = add_features(fake_ohlcv, cfg).dropna()
    rsi_col = f"rsi_{cfg.features.rsi_period}"
    assert df[rsi_col].between(0, 100).all()
    assert (df["bb_width"] > 0).all()
    assert (df[f"atr_{cfg.features.atr_period}"] > 0).all()
