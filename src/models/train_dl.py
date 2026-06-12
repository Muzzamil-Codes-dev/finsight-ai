"""Shared training loop for every deep model in FinSight AI.

The LSTM, GRU and Transformer modules each define only their architecture
and call `run_training()` from here, so all three are trained and evaluated
under identical conditions:

  * seeded for reproducibility
  * class-weighted cross-entropy (UP dominates the labels)
  * Adam optimiser, early stopping on validation macro-F1
  * best weights restored, saved to models/{ticker}_{model}.pt
  * metrics merged into results/dl_metrics.json (one file for all DL models)
"""

import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import absolute_path, load_config
from src.evaluation.metrics import classification_metrics
from src.models.datasets import build_sequence_splits

N_CLASSES = 3


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader; return (y_true, y_pred) as numpy arrays."""
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def class_weights(y_train: np.ndarray, device) -> torch.Tensor:
    """Inverse-frequency weights, same idea as sklearn's 'balanced'."""
    counts = np.bincount(y_train, minlength=N_CLASSES)
    weights = len(y_train) / (N_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one(model: nn.Module, splits: dict, cfg, device) -> nn.Module:
    """Train one model with early stopping; return it with best weights loaded."""
    dl_cfg = cfg.models.deep_learning
    train_loader = DataLoader(splits["train"], batch_size=dl_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(splits["val"], batch_size=dl_cfg.batch_size)

    criterion = nn.CrossEntropyLoss(weight=class_weights(splits["train"].y.numpy(), device))
    optimizer = torch.optim.Adam(model.parameters(), lr=dl_cfg.learning_rate)

    best_f1, best_state, stale_epochs = -1.0, None, 0
    for epoch in range(1, dl_cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        train_loss = total_loss / len(splits["train"])

        y_true, y_pred = predict(model, val_loader, device)
        val_f1 = classification_metrics(y_true, y_pred)["macro_f1"]

        if val_f1 > best_f1:
            best_f1, stale_epochs = val_f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"    epoch {epoch:02d}  loss {train_loss:.3f}  val macro-F1 {val_f1:.3f}  *")
        else:
            stale_epochs += 1
            if stale_epochs >= dl_cfg.patience:
                print(f"    early stop at epoch {epoch} (best val macro-F1 {best_f1:.3f})")
                break

    model.load_state_dict(best_state)
    return model


def run_training(model_name: str, build_model, tickers: list[str] | None = None) -> None:
    """Train `model_name` for every ticker and merge metrics into dl_metrics.json.

    `build_model(n_features, cfg)` must return a fresh nn.Module whose
    forward maps (batch, seq_len, n_features) -> (batch, 3) logits.
    """
    cfg = load_config()
    set_seed(cfg.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tickers = tickers or cfg.data.tickers
    models_dir = absolute_path(cfg.models.output_dir)
    results_dir = absolute_path(cfg.models.results_dir)

    results_path = results_dir / "dl_metrics.json"
    all_metrics = json.loads(results_path.read_text()) if results_path.exists() else {}

    summary_rows = []
    for ticker in tickers:
        splits = build_sequence_splits(ticker, cfg)
        n_features = splits["train"].X.shape[2]
        print(
            f"[{model_name}] {ticker}: train {len(splits['train'])} / "
            f"val {len(splits['val'])} / test {len(splits['test'])} sequences "
            f"({n_features} features, device={device.type})"
        )

        model = build_model(n_features, cfg).to(device)
        model = train_one(model, splits, cfg, device)

        torch.save(model.state_dict(), models_dir / f"{ticker}_{model_name}.pt")
        # Same content as the baselines' scaler file — kept in sync so any
        # consumer can scale inputs for either model family.
        joblib.dump(
            {"scaler": splits["scaler"], "features": splits["feature_cols"]},
            models_dir / f"{ticker}_scaler.joblib",
        )

        ticker_metrics = all_metrics.setdefault(ticker, {}).setdefault(model_name, {})
        for split in ("val", "test"):
            loader = DataLoader(splits[split], batch_size=cfg.models.deep_learning.batch_size)
            y_true, y_pred = predict(model, loader, device)
            ticker_metrics[split] = classification_metrics(y_true, y_pred)

        test_f1 = ticker_metrics["test"]["macro_f1"]
        print(f"    -> test macro-F1 {test_f1:.3f}, saved {ticker}_{model_name}.pt")
        summary_rows.append({"ticker": ticker, "test_macro_f1": test_f1})

    results_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    summary = pd.DataFrame(summary_rows).set_index("ticker").round(3)
    print(f"\n[{model_name}] test macro-F1 summary:\n{summary.to_string()}")
    print(f"Metrics merged into {results_path}")
