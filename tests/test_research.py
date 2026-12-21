"""Regression tests for the terminal's annual forecasts and diagnostic data."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.features import add_labels
from src.research import evaluate, feature_ic, reliability


@pytest.fixture
def example():
    cfg = load_config()
    cfg.split.val_end = "2023-12-31"
    cfg.models.baselines.random_forest.n_estimators = 8
    rng = np.random.default_rng(322)
    dates = pd.bdate_range("2023-07-03", "2025-01-30")
    close = 100 * np.exp(rng.normal(0, 0.02, len(dates)).cumsum())
    data = pd.DataFrame({"Close": close}, index=dates)
    data["vol_20d"] = data.Close.pct_change().rolling(20).std()
    data["ret_1d"] = data.Close.pct_change()
    frame = add_labels(data.dropna(), cfg)
    return frame, cfg


def test_yearly_purge_and_fold_priors(example):
    frame, cfg = example
    result = evaluate(frame, cfg, "random_forest")
    json.dumps(result, allow_nan=False)
    test = frame.loc["2024":]
    observed = test.dropna(subset=["label_end"])
    assert len(result["prob"]) == len(test)
    assert np.sum(result["matrix"]) == len(observed)
    assert sum(b["count"] for b in result["calibration"]) == len(observed)
    assert len(result["foldDates"]) == len(result["folds"]) == 2

    # Independently reconstruct each training set by number of sessions.
    prior_errors = []
    high_count = 0
    for dates, fold in zip(result["foldDates"], result["folds"], strict=True):
        year, train_count, test_count, _ = fold
        block = observed.loc[str(year)]
        train = frame.loc[: block.index[0]].iloc[: -(cfg.labels.horizon_days + 1)]
        assert train_count == len(train)
        assert test_count == len(block)
        assert dates == {
            "year": year,
            "trainStart": str(train.index[0].date()),
            "trainEnd": str(train.index[-1].date()),
            "labelEnd": str(train.label_end.max().date()),
            "testStart": str(block.index[0].date()),
            "testEnd": str(block.index[-1].date()),
        }
        assert dates["labelEnd"] < dates["testStart"]
        base = np.bincount(train.label, minlength=3) / len(train)
        prior_errors.extend(((np.eye(3)[block.label] - base) ** 2).sum(axis=1))
        high_count += (block.vol_20d > train.vol_20d.median()).sum()

    assert result["priorBrier"] == pytest.approx(np.mean(prior_errors))
    forecasts = np.array(result["prob"])[: len(observed)]
    assert result["brier"] == pytest.approx(
        ((np.eye(3)[observed.label] - forecasts) ** 2).sum(axis=1).mean()
    )
    assert {r["name"]: r["count"] for r in result["regimes"]} == {
        "High": high_count,
        "Low": len(observed) - high_count,
    }


def test_pending_predictions_do_not_change_scores(example):
    frame, cfg = example
    before = evaluate(frame, cfg, "random_forest")
    frame.loc[frame.label_end.isna(), "label"] = 2
    frame.loc[frame.label_end.isna(), "vol_20d"] = 10
    after = evaluate(frame, cfg, "random_forest")
    pending = cfg.labels.horizon_days
    assert before.pop("prob")[:-pending] == after.pop("prob")[:-pending]
    assert before == after


def test_no_training_on_labels_crossing_first_day(example):
    frame, cfg = example
    prior_year = frame.loc[:"2024"].copy()
    first = evaluate(prior_year, cfg, "random_forest")
    overlap = (prior_year.index.year == 2023) & (prior_year.label_end.dt.year == 2024)
    assert overlap.sum() == cfg.labels.horizon_days
    prior_year.loc[overlap, "label"] = 0
    prior_year.loc[overlap, "vol_20d"] = 100
    assert first == evaluate(prior_year, cfg, "random_forest")


def test_reliability_decile_boundaries():
    probabilities = np.array([[0.4, 0.35, 0.25], [0.1, 0.49, 0.41], [0.0, 0.0, 1.0]])
    mid, top = reliability(probabilities, np.array([0, 0, 2]))
    assert mid == pytest.approx(
        {"lower": 0.4, "upper": 0.5, "confidence": 0.445, "accuracy": 0.5, "count": 2}
    )
    assert top["lower"] == 0.9
    assert top["confidence"] == top["accuracy"] == top["count"] == 1


def test_rank_ic_recomputes_ranks_per_horizon(example):
    frame, _ = example
    frame["constant"] = 1
    scores = feature_ic(frame, ["ret_1d", "constant"])
    assert scores["constant"] == [None] * 3
    for i, horizon in enumerate((1, 5, 10)):
        forward = frame.Close.shift(-horizon) / frame.Close - 1
        expected = frame.ret_1d.corr(forward, method="spearman")
        assert scores["ret_1d"][i] == pytest.approx(expected)


def test_insufficient_history_is_explicit(example):
    frame, cfg = example
    with pytest.raises(ValueError, match="resolved test target"):
        evaluate(frame.loc[:"2024-01-02"], cfg, "random_forest")
    frame["label"] = 1
    with pytest.raises(ValueError, match="all three training classes"):
        evaluate(frame, cfg, "random_forest")
