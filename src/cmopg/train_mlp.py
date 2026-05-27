import argparse
from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .utils import load_config, ensure_dirs
from .train_gnn import (
    load_omics_indexed,
    build_context_tables,
    load_pairs,
    standardize_pair_features,
)


class TabularMLP(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),

            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)

    mse = mean_squared_error(y_true, y_pred)

    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 2 else float("nan"),
        "spearman": float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 2 else float("nan"),
    }


@torch.no_grad()
def evaluate(model, features, y, batch_size=65536):
    model.eval()

    preds = []
    ys = []

    ds = TensorDataset(features, y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    for xb, yb in dl:
        pred = model(xb)
        preds.append(pred.cpu().numpy())
        ys.append(yb.cpu().numpy())

    preds = np.concatenate(preds)
    ys = np.concatenate(ys)

    return metrics(ys, preds)


def main(config, split="random"):
    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    with open(proc / "graph_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    split_dir = proc / f"splits_{split}"
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}. Run splits.py first.")

    expr, mut, cn = load_omics_indexed(proc, cfg)
    graph_genes = metadata["genes"]
    context = build_context_tables(proc, expr, mut, cn, graph_genes)

    print(f"Loading split: {split}")

    train_batch = load_pairs(split_dir / "train.csv", metadata, cfg, expr, mut, cn, context)
    valid_batch = load_pairs(split_dir / "valid.csv", metadata, cfg, expr, mut, cn, context)
    test_batch = load_pairs(split_dir / "test.csv", metadata, cfg, expr, mut, cn, context)

    train_batch, valid_batch, test_batch = standardize_pair_features(
        train_batch,
        valid_batch,
        test_batch,
    )

    _, _, X_train, y_train = train_batch
    _, _, X_valid, y_valid = valid_batch
    _, _, X_test, y_test = test_batch

    print(f"Train pairs: {len(y_train):,}")
    print(f"Valid pairs: {len(y_valid):,}")
    print(f"Test pairs: {len(y_test):,}")
    print(f"Feature dim: {X_train.shape[1]}")

    model = TabularMLP(input_dim=X_train.shape[1], hidden_dim=128)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=1e-4,
    )

    train_ds = TensorDataset(X_train, y_train)
    train_dl = DataLoader(
        train_ds,
        batch_size=65536,
        shuffle=True,
        drop_last=False,
    )

    epochs = int(cfg["model"]["epochs"])
    best_valid = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0

        for xb, yb in train_dl:
            opt.zero_grad()
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            total_loss += loss.item() * len(yb)
            n_seen += len(yb)

        avg_loss = total_loss / max(n_seen, 1)
        valid_metrics = evaluate(model, X_valid, y_valid)

        if valid_metrics["rmse"] < best_valid:
            best_valid = valid_metrics["rmse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"epoch={epoch:03d} loss={avg_loss:.4f} valid_rmse={valid_metrics['rmse']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    results = {
        "split": split,
        "valid": evaluate(model, X_valid, y_valid),
        "test": evaluate(model, X_test, y_test),
    }

    out_path = outputs / f"mlp_results_{split}.json"

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(model.state_dict(), outputs / f"tabular_mlp_model_{split}.pt")

    print(json.dumps(results, indent=2))
    print(f"Saved model and results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    parser.add_argument("--split", default="random", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    args = parser.parse_args()
    main(args.config, args.split)
