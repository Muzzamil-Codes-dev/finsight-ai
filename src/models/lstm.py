"""LSTM classifier for FinSight AI.

Reads a window of the last `sequence_length` days of features and predicts
the 3-class movement label for the configured horizon. Architecture and
training hyperparameters come from config.yaml; the training loop itself
is shared with the GRU and Transformer (src/models/train_dl.py).

Run from the project root:
    python -m src.models.lstm
    python -m src.models.lstm --tickers AAPL
"""

import argparse

from torch import nn

from src.models.train_dl import N_CLASSES, run_training


class LSTMClassifier(nn.Module):
    """Stacked LSTM -> dropout -> linear head on the final time step."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, N_CLASSES),
        )

    def forward(self, x):  # x: (batch, seq_len, n_features)
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]   # representation of the most recent day
        return self.head(last_step)    # (batch, 3) logits


def build(n_features: int, cfg) -> LSTMClassifier:
    p = cfg.models.deep_learning.lstm
    return LSTMClassifier(n_features, p.hidden_size, p.num_layers, p.dropout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the LSTM for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    args = parser.parse_args()
    run_training("lstm", build, args.tickers)


if __name__ == "__main__":
    main()
