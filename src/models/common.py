"""Shared helpers used by every model in FinSight AI."""

import pandas as pd


def time_split(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a date-indexed frame chronologically into train / val / test.

    Boundaries come from config.yaml:
        train: start .. train_end
        val:   train_end .. val_end
        test:  after val_end

    Never shuffles — with time series, a random split would let the model
    train on days that come *after* the days it is tested on.
    """
    train_end = pd.Timestamp(cfg.split.train_end)
    val_end = pd.Timestamp(cfg.split.val_end)

    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]
    return train, val, test
