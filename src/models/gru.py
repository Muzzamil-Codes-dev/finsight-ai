"""GRU classifier for FinSight AI.

Identical setup to the LSTM (same windows, loss, optimiser, early stopping
via src/models/train_dl.py) — only the recurrent cell differs. GRUs have
fewer gates than LSTMs (no separate cell state), so fewer parameters; on
small noisy datasets they sometimes generalise better.

Run from the project root:
    python -m src.models.gru
    python -m src.models.gru --tickers AAPL
"""

import argparse

from torch import nn

from src.models.train_dl import N_CLASSES, run_training


class GRUClassifier(nn.Module):
    """Stacked GRU -> dropout -> linear head on the final time step."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(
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
        output, _ = self.gru(x)
        last_step = output[:, -1, :]   # representation of the most recent day
        return self.head(last_step)    # (batch, 3) logits


def build(n_features: int, cfg) -> GRUClassifier:
    p = cfg.models.deep_learning.gru
    return GRUClassifier(n_features, p.hidden_size, p.num_layers, p.dropout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GRU for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    args = parser.parse_args()
    run_training("gru", build, args.tickers)


if __name__ == "__main__":
    main()
