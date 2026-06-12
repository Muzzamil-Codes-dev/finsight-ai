"""Transformer classifier for FinSight AI.

An encoder-only Transformer over the 30-day feature window. Unlike RNNs,
self-attention has no built-in sense of order, so we add sinusoidal
positional encodings; we then pool the encoded sequence (mean over time)
and classify. Same training loop / loss / early stopping as the RNNs
(src/models/train_dl.py), so results are directly comparable.

Run from the project root:
    python -m src.models.transformer
    python -m src.models.transformer --tickers AAPL
"""

import argparse
import math

import torch
from torch import nn

from src.models.train_dl import N_CLASSES, run_training


class PositionalEncoding(nn.Module):
    """Classic sinusoidal positional encoding (Vaswani et al., 2017).

    Adds a fixed position-dependent signal so the attention layers can tell
    day 1 of the window from day 30.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):  # x: (batch, seq_len, d_model)
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    """Linear input projection -> positional encoding -> encoder -> mean-pool -> head."""

    def __init__(
        self,
        n_features: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ):
        super().__init__()
        # Project the raw features up to the model width the encoder expects.
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, N_CLASSES),
        )

    def forward(self, x):  # x: (batch, seq_len, n_features)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        encoded = self.encoder(x)        # (batch, seq_len, d_model)
        pooled = encoded.mean(dim=1)     # average over the time axis
        return self.head(pooled)         # (batch, 3) logits


def build(n_features: int, cfg) -> TransformerClassifier:
    p = cfg.models.deep_learning.transformer
    return TransformerClassifier(
        n_features,
        d_model=p.d_model,
        nhead=p.nhead,
        num_layers=p.num_layers,
        dim_feedforward=p.dim_feedforward,
        dropout=p.dropout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Transformer for FinSight AI")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override config tickers")
    args = parser.parse_args()
    run_training("transformer", build, args.tickers)


if __name__ == "__main__":
    main()
