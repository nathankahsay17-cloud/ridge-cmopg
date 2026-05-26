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
from .models import CMOPGEncoder
from .train_gnn import (
    load_omics_indexed,
    build_context_tables,
    load_pairs,
    standardize_pair_features,
)


class ResidualCMOPG(nn.Module):
    """
    Residual C-MOPG.

    Main prediction:
        tabular MLP prediction

    Graph contribution:
        small residual correction from HGT graph embeddings

    This protects the strong tabular baseline while testing whether
    the graph adds useful biological signal.
    """

    def __init__(self, metadata, pair_feat_dim=11, hidden_dim=128, tab_hidden=128):
        super().__init__()

        self.encoder = CMOPGEncoder(
            metadata=metadata,
            hidden_dim=hidden_dim,
            num_layers=2,
            heads=2,
        )

        # Strong tabular branch: this should approximate the Tabular MLP baseline.
        self.tabular_mlp = nn.Sequential(
            nn.Linear(pair_feat_dim, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(tab_hidden, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(tab_hidden, tab_hidden // 2),
            nn.ReLU(),

            nn.Linear(tab_hidden // 2, 1),
        )

        # Graph residual branch: learns a correction only.
        self.graph_residual = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),

            nn.Linear(hidden_dim // 2, 1),
        )

        # Gate controls how much graph correction is used per pair.
        self.gate = nn.Sequential(
            nn.Linear(pair_feat_dim, tab_hidden // 2),
            nn.ReLU(),
            nn.Linear(tab_hidden // 2, 1),
            nn.Sigmoid(),
        )

        # Start graph correction almost off.
        # scale = 0.25 * sigmoid(residual_logit)
        # Initial value around 0.00008, so tabular MLP is protected.
        self.residual_logit = nn.Parameter(torch.tensor(-2.0))

    def freeze_tabular(self):
        for p in self.tabular_mlp.parameters():
            p.requires_grad = False

    def unfreeze_tabular(self):
        for p in self.tabular_mlp.parameters():
            p.requires_grad = True

    def tabular_forward(self, pair_features):
        pair_features = torch.nan_to_num(pair_features.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return self.tabular_mlp(pair_features).squeeze(-1)

    def forward(self, data, cell_idx, gene_idx, pair_features, use_graph=True):
        pair_features = torch.nan_to_num(pair_features.float(), nan=0.0, posinf=0.0, neginf=0.0)

        tab_pred = self.tabular_mlp(pair_features).squeeze(-1)

        if not use_graph:
            return tab_pred

        z = self.encoder(data.x_dict, data.edge_index_dict)

        cell_z = z["cell_line"][cell_idx]
        gene_z = z["gene"][gene_idx]
        perturb_flag = torch.ones((cell_z.size(0), 1), device=cell_z.device)

        graph_input = torch.cat([cell_z, gene_z, perturb_flag], dim=-1)
        residual = self.graph_residual(graph_input).squeeze(-1)

        gate = self.gate(pair_features).squeeze(-1)

        # Graph correction is intentionally bounded.
        residual_scale = 0.50 * torch.sigmoid(self.residual_logit)

        return tab_pred + residual_scale * gate * residual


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
def evaluate_tabular(model, features, y, batch_size=65536):
    model.eval()

    preds = []
    ys = []

    dl = DataLoader(TensorDataset(features, y), batch_size=batch_size, shuffle=False)

    for xb, yb in dl:
        pred = model.tabular_forward(xb)
        preds.append(pred.cpu().numpy())
        ys.append(yb.cpu().numpy())

    return metrics(np.concatenate(ys), np.concatenate(preds))


@torch.no_grad()
def evaluate_residual(model, data, batch):
    model.eval()
    cell_idx, gene_idx, pair_feat, y = batch
    pred = model(data, cell_idx, gene_idx, pair_feat, use_graph=True)
    return metrics(y.cpu().numpy(), pred.cpu().numpy())


def load_all_batches(proc, cfg, split):
    with open(proc / "graph_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    expr, mut, cn = load_omics_indexed(proc, cfg)
    graph_genes = metadata["genes"]
    context = build_context_tables(proc, expr, mut, cn, graph_genes)

    split_dir = proc / f"splits_{split}"
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}. Run splits.py first.")

    print(f"Loading split: {split}")

    train_batch = load_pairs(split_dir / "train.csv", metadata, cfg, expr, mut, cn, context)
    valid_batch = load_pairs(split_dir / "valid.csv", metadata, cfg, expr, mut, cn, context)
    test_batch = load_pairs(split_dir / "test.csv", metadata, cfg, expr, mut, cn, context)

    train_batch, valid_batch, test_batch = standardize_pair_features(
        train_batch,
        valid_batch,
        test_batch,
    )

    return metadata, train_batch, valid_batch, test_batch


def train_tabular_stage(model, train_batch, valid_batch, tab_epochs=50, lr=5e-4):
    _, _, X_train, y_train = train_batch
    _, _, X_valid, y_valid = valid_batch

    model.unfreeze_tabular()

    # Only optimize tabular branch first.
    opt = torch.optim.AdamW(
        model.tabular_mlp.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    dl = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=65536,
        shuffle=True,
        drop_last=False,
    )

    best_valid = float("inf")
    best_state = None

    print("\nSTAGE 1: training tabular MLP base predictor")

    for epoch in range(1, tab_epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0

        for xb, yb in dl:
            opt.zero_grad()
            pred = model.tabular_forward(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.tabular_mlp.parameters(), max_norm=1.0)
            opt.step()

            total_loss += loss.item() * len(yb)
            n_seen += len(yb)

        avg_loss = total_loss / max(n_seen, 1)
        valid_metrics = evaluate_tabular(model, X_valid, y_valid)

        if valid_metrics["rmse"] < best_valid:
            best_valid = valid_metrics["rmse"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"tab_epoch={epoch:03d} "
            f"loss={avg_loss:.4f} "
            f"valid_rmse={valid_metrics['rmse']:.4f} "
            f"valid_pearson={valid_metrics['pearson']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def train_residual_stage(model, data, train_batch, valid_batch, residual_epochs=30, lr=3e-4):
    model.freeze_tabular()

    residual_params = (
        list(model.encoder.parameters())
        + list(model.graph_residual.parameters())
        + list(model.gate.parameters())
        + [model.residual_logit]
    )

    opt = torch.optim.AdamW(
        residual_params,
        lr=lr,
        weight_decay=1e-4,
    )

    best_valid = float("inf")
    best_state = None

    print("\nSTAGE 2: training graph residual correction")

    for epoch in range(1, residual_epochs + 1):
        model.train()

        cell_idx, gene_idx, pair_feat, y = train_batch

        opt.zero_grad()
        pred = model(data, cell_idx, gene_idx, pair_feat, use_graph=True)

        mse_loss = F.mse_loss(pred, y)

        # Very small regularization on graph correction scale.
        scale = 0.50 * torch.sigmoid(model.residual_logit)
        reg_loss = 0.001 * scale.pow(2)

        loss = mse_loss + reg_loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(residual_params, max_norm=1.0)
        opt.step()

        valid_metrics = evaluate_residual(model, data, valid_batch)

        if valid_metrics["rmse"] < best_valid:
            best_valid = valid_metrics["rmse"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"res_epoch={epoch:03d} "
            f"loss={loss.item():.4f} "
            f"valid_rmse={valid_metrics['rmse']:.4f} "
            f"valid_pearson={valid_metrics['pearson']:.4f} "
            f"res_scale={scale.item():.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def main(config, split="random", tab_epochs=50, residual_epochs=30):
    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    data = torch.load(proc / "heterodata.pt", weights_only=False)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(proc, cfg, split)

    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    model = ResidualCMOPG(
        metadata=data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    # Initialize lazy graph parameters before saving/loading state_dict.
    # Stage 1 trains only the tabular branch, so without this dummy graph
    # forward pass, the HGT encoder's Lazy Linear layers remain uninitialized.
    with torch.no_grad():
        sample_cell = train_batch[0][:2]
        sample_gene = train_batch[1][:2]
        sample_feat = train_batch[2][:2]
        _ = model(data, sample_cell, sample_gene, sample_feat, use_graph=True)

    model = train_tabular_stage(
        model,
        train_batch,
        valid_batch,
        tab_epochs=tab_epochs,
        lr=5e-4,
    )

    tab_valid = evaluate_tabular(model, valid_batch[2], valid_batch[3])
    tab_test = evaluate_tabular(model, test_batch[2], test_batch[3])

    print("\nTABULAR-ONLY PERFORMANCE INSIDE RESIDUAL MODEL")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    model = train_residual_stage(
        model,
        data,
        train_batch,
        valid_batch,
        residual_epochs=residual_epochs,
        lr=3e-4,
    )

    residual_valid = evaluate_residual(model, data, valid_batch)
    residual_test = evaluate_residual(model, data, test_batch)

    results = {
        "split": split,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "residual_cmopg": {
            "valid": residual_valid,
            "test": residual_test,
        },
        "residual_scale": float((0.25 * torch.sigmoid(model.residual_logit)).item()),
    }

    out_path = outputs / f"residual_cmopg_results_{split}.json"

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(model.state_dict(), outputs / f"residual_cmopg_model_{split}.pt")

    print("\nFINAL RESULTS")
    print(json.dumps(results, indent=2))
    print(f"Saved model and results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    parser.add_argument("--split", default="random", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    args = parser.parse_args()

    main(
        config=args.config,
        split=args.split,
        tab_epochs=args.tab_epochs,
        residual_epochs=args.residual_epochs,
    )
