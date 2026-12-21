from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest.execution import net_returns, open_returns
from src.data.features import add_labels, get_feature_columns
from src.models.common import date_folds, time_split


def test_purge_and_group_dates():
    dates = pd.bdate_range("2023-01-02", periods=48)
    cfg = SimpleNamespace(
        labels=SimpleNamespace(horizon_days=3, up_threshold=0.01, down_threshold=-0.01),
        split=SimpleNamespace(train_end=dates[19], val_end=dates[32]),
    )
    df = add_labels(pd.DataFrame({"Close": range(1, 49)}, index=dates), cfg).dropna()
    assert "label_end" not in get_feature_columns(df)
    train, val, test = time_split(df, cfg)
    assert train.index.max() == dates[16]
    assert val.index.min() == dates[20]
    assert val.index.max() == dates[29]
    assert test.index.min() == dates[33]
    pool = pd.concat([df, df.iloc[1:]]).sort_index()
    for fit, check in date_folds(pool):
        assert pool.iloc[fit].label_end.max() < pool.index[check].min()
        assert len(check) == pool.index.isin(pool.index[check]).sum()


def test_open_execution_and_entry_cost():
    result = open_returns(pd.Series([2, 0, 1, 1]), pd.Series([50, 100, 110, 99]))
    assert list(result.index) == [2, 3]
    assert list(result.pred) == [2, 0]
    daily, turnover = net_returns(
        result.pred.map({2: 1, 0: -1}), result.next_return, 0.001
    )
    assert list(turnover) == [1, 2]
    assert list(daily) == pytest.approx([0.099, 0.098])


def test_partial_bars_removed_until_new_york_close():
    from src.data.collect import completed_sessions

    frame = pd.DataFrame(
        {"Close": [101, 102]}, index=pd.to_datetime(["2025-07-09", "2025-07-10"])
    )
    before = pd.Timestamp("2025-07-10 19:59:59", tz="UTC")
    assert len(completed_sessions(frame, before)) == 1
    assert len(completed_sessions(frame, before + pd.Timedelta(seconds=1))) == 2
