"""Chronological splits based on the last price used by each target."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def label_dates(df):
    if "label_end" not in df:
        raise ValueError("Rebuild processed data with python -m src.data.features")
    return pd.to_datetime(df["label_end"])


def time_split(df, cfg):
    train_end = pd.Timestamp(cfg.split.train_end)
    val_end = pd.Timestamp(cfg.split.val_end)
    end = label_dates(df)
    train = df[end <= train_end]
    val = df[(df.index > train_end) & (end <= val_end)]
    test = df[(df.index > val_end) & end.notna()]
    return train, val, test


def date_folds(frame):
    """Keep tickers on the same session together, even on sparse calendars."""
    dates = frame.index.unique().sort_values()
    end = label_dates(frame)
    for _, valid in TimeSeriesSplit(n_splits=3).split(dates):
        start = dates[valid[0]]
        train_rows = np.flatnonzero((frame.index < start) & (end < start))
        if not len(train_rows):
            raise ValueError("Insufficient training history after purging")
        yield train_rows, np.flatnonzero(frame.index.isin(dates[valid]))
