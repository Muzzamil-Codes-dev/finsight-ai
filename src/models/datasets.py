"""Sliding-window sequence datasets for the deep models (LSTM/GRU/Transformer).

One sample = the last `sequence_length` days of scaled features, paired with
the label of the final day in the window.

Leakage rules:
  * Split membership is decided by the LABEL date, so no train label ever
    comes from the val/test period.
  * Windows may look back across a split boundary — that is legal, because
    at prediction time in 2024 you genuinely have 2023 history available.
  * The StandardScaler is fitted on TRAIN rows only, then applied everywhere.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from src.data.features import get_feature_columns, load_processed
from src.models.common import time_split


class SequenceDataset(Dataset):
    """Wraps pre-built (n_samples, seq_len, n_features) arrays for PyTorch."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)              # float32
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_sequence_splits(ticker: str, cfg) -> dict:
    """Build train/val/test SequenceDatasets for one ticker.

    Returns a dict with the three datasets plus the fitted scaler and the
    feature list (saved later so inference scales inputs identically).
    """
    df = load_processed(ticker)
    feature_cols = get_feature_columns(df)
    seq_len = cfg.models.deep_learning.sequence_length

    # Fit the scaler on the train rows only.
    train_rows, _, _ = time_split(df, cfg)
    scaler = StandardScaler().fit(train_rows[feature_cols])
    X_all = scaler.transform(df[feature_cols]).astype(np.float32)
    y_all = df["label"].to_numpy()

    train_end = pd.Timestamp(cfg.split.train_end)
    val_end = pd.Timestamp(cfg.split.val_end)

    buckets: dict[str, tuple[list, list]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    # The first seq_len-1 rows can't form a full window and are skipped.
    for i in range(seq_len - 1, len(df)):
        label_date = df.index[i]
        if label_date <= train_end:
            split = "train"
        elif label_date <= val_end:
            split = "val"
        else:
            split = "test"
        windows, labels = buckets[split]
        windows.append(X_all[i - seq_len + 1 : i + 1])
        labels.append(y_all[i])

    out = {
        split: SequenceDataset(np.stack(windows), np.asarray(labels))
        for split, (windows, labels) in buckets.items()
    }
    out["scaler"] = scaler
    out["feature_cols"] = feature_cols
    return out
