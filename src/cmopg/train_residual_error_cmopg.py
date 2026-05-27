import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .utils import load_config, ensure_dirs
from .models import CMOPGEncoder
from .train_residual_ablation import (
    MISSING_MAP,
    apply_missing_mode,
    shuffle_graph_edges,
)
from .train_residual_cmopg import (
    load_all_batches,
    evaluate_tabular,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def remove_cell_line_gene_edges(data):
    """
    Remove all graph edges involving cell_line nodes.

    Purpose:
      Tabular branch already captures cell-line omics.
      Graph branch should focus on biological topology:
        gene-gene STRING edges
        gene-pathway Reactome/MSigDB edges

    This does not modify files on disk.
    It only modifies the in-memory HeteroData object during training.
    """
    data = copy.deepcopy(data)

    removed = []
    for edge_type in list(data.edge_types):
        src, rel, dst = edge_type
        if src == "cell_line" or dst == "cell_line":
            try:
                del data[edge_type]
                removed.append(edge_type)
            except Exception as e:
                print(f"Warning: could not remove edge type {edge_type}: {e}")

    print(f"Removed cell-line edge types: {removed}")
    print(f"Remaining edge types: {data.edge_types}")

    return data



class ResidualErrorCMOPG(nn.Module):
    """
    Residual-error C-MOPG.

    Stage 1:
        Train tabular MLP to predict dependency score.

    Stage 2:
        Freeze tabular MLP.
        Compute residual target:
            residual_target = y_true - tabular_prediction

        Train graph branch to predict residual_target.

    Final:
        y_hat = tabular_prediction + alpha * graph_residual_prediction

    alpha is selected on validation data.
    """

    def __init__(self, metadata, pair_feat_dim=11, hidden_dim=128, tab_hidden=128):
        super().__init__()

        self.encoder = CMOPGEncoder(
            metadata=metadata,
            hidden_dim=hidden_dim,
            num_layers=2,
            heads=2,
        )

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

        self.graph_residual = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),

            nn.Linear(hidden_dim // 2, 1),
        )

    def freeze_tabular(self):
        for p in self.tabular_mlp.parameters():
            p.requires_grad = False

    def unfreeze_tabular(self):
        for p in self.tabular_mlp.parameters():
            p.requires_grad = True

    def tabular_forward(self, pair_features):
        pair_features = torch.nan_to_num(pair_features.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return self.tabular_mlp(pair_features).squeeze(-1)

    def graph_residual_forward(self, data, cell_idx, gene_idx):
        z = self.encoder(data.x_dict, data.edge_index_dict)

        cell_z = z["cell_line"][cell_idx]
        gene_z = z["gene"][gene_idx]
        perturb_flag = torch.ones((cell_z.size(0), 1), device=cell_z.device)

        graph_input = torch.cat([cell_z, gene_z, perturb_flag], dim=-1)
        return self.graph_residual(graph_input).squeeze(-1)

    def final_forward(self, data, cell_idx, gene_idx, pair_features, alpha):
        tab_pred = self.tabular_forward(pair_features)
        graph_res = self.graph_residual_forward(data, cell_idx, gene_idx)
        return tab_pred + alpha * graph_res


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
def predict_tabular(model, batch):
    model.eval()
    _, _, pair_feat, _ = batch
    return model.tabular_forward(pair_feat).detach()


@torch.no_grad()
def predict_graph_residual(model, data, batch):
    model.eval()
    cell_idx, gene_idx, _, _ = batch
    return model.graph_residual_forward(data, cell_idx, gene_idx).detach()


def score_for_alpha_metric(m, metric):
    if metric == "pearson":
        return m["pearson"]
    if metric == "spearman":
        return m["spearman"]
    if metric == "rmse":
        return -m["rmse"]
    raise ValueError(f"Unknown alpha metric: {metric}")


def tune_alpha(y_valid, tab_valid_pred, graph_valid_pred, metric="pearson"):
    y_np = y_valid.cpu().numpy()
    tab_np = tab_valid_pred.cpu().numpy()
    graph_np = graph_valid_pred.cpu().numpy()

    alpha_grid = [
        0.0,
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
        0.05,
        0.10,
        0.20,
        0.30,
        0.50,
        0.75,
        1.00,
    ]

    best_alpha = 0.0
    best_metrics = None
    best_score = -float("inf")

    all_alpha_results = []

    for alpha in alpha_grid:
        pred = tab_np + alpha * graph_np
        m = metrics(y_np, pred)
        s = score_for_alpha_metric(m, metric)

        all_alpha_results.append({
            "alpha": alpha,
            **m,
        })

        if s > best_score:
            best_score = s
            best_alpha = alpha
            best_metrics = m

    return best_alpha, best_metrics, all_alpha_results


def train_tabular_stage(model, train_batch, valid_batch, tab_epochs=50, lr=5e-4):
    _, _, X_train, y_train = train_batch
    _, _, X_valid, y_valid = valid_batch

    model.unfreeze_tabular()

    opt = torch.optim.AdamW(
        model.tabular_mlp.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    best_valid = float("inf")
    best_state = None

    print("\nSTAGE 1: training tabular MLP base predictor")

    # Manual mini-batching to avoid importing DataLoader here.
    batch_size = 65536
    n = len(y_train)

    for epoch in range(1, tab_epochs + 1):
        model.train()

        perm = torch.randperm(n)
        total_loss = 0.0
        n_seen = 0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_train[idx]
            yb = y_train[idx]

            opt.zero_grad()
            pred = model.tabular_forward(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.tabular_mlp.parameters(), max_norm=1.0)
            opt.step()

            total_loss += loss.item() * len(yb)
            n_seen += len(yb)

        avg_loss = total_loss / max(n_seen, 1)

        with torch.no_grad():
            valid_pred = model.tabular_forward(X_valid)
            valid_metrics = metrics(y_valid.cpu().numpy(), valid_pred.cpu().numpy())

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
            f"valid_pearson={valid_metrics['pearson']:.4f} "
            f"valid_spearman={valid_metrics['spearman']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def train_graph_residual_on_error(model, data, train_batch, valid_batch, residual_epochs=30, lr=3e-4):
    """
    Train graph branch to predict:
        y_true - tabular_prediction
    """

    model.freeze_tabular()

    cell_train, gene_train, _, y_train = train_batch
    cell_valid, gene_valid, _, y_valid = valid_batch

    with torch.no_grad():
        tab_train_pred = predict_tabular(model, train_batch)
        residual_target_train = y_train - tab_train_pred

        tab_valid_pred = predict_tabular(model, valid_batch)
        residual_target_valid = y_valid - tab_valid_pred

    residual_params = list(model.encoder.parameters()) + list(model.graph_residual.parameters())

    opt = torch.optim.AdamW(
        residual_params,
        lr=lr,
        weight_decay=1e-4,
    )

    best_valid = float("inf")
    best_state = None

    print("\nSTAGE 2: training graph branch to predict MLP residual error")
    print(f"Train residual target mean: {residual_target_train.mean().item():.6f}")
    print(f"Train residual target std:  {residual_target_train.std().item():.6f}")

    for epoch in range(1, residual_epochs + 1):
        model.train()

        opt.zero_grad()

        graph_res_train = model.graph_residual_forward(data, cell_train, gene_train)

        loss = F.mse_loss(graph_res_train, residual_target_train)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(residual_params, max_norm=1.0)
        opt.step()

        with torch.no_grad():
            graph_res_valid = model.graph_residual_forward(data, cell_valid, gene_valid)
            valid_residual_metrics = metrics(
                residual_target_valid.cpu().numpy(),
                graph_res_valid.cpu().numpy(),
            )

        if valid_residual_metrics["rmse"] < best_valid:
            best_valid = valid_residual_metrics["rmse"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"res_epoch={epoch:03d} "
            f"res_loss={loss.item():.6f} "
            f"valid_res_rmse={valid_residual_metrics['rmse']:.6f} "
            f"valid_res_pearson={valid_residual_metrics['pearson']:.4f} "
            f"valid_res_spearman={valid_residual_metrics['spearman']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


@torch.no_grad()
def evaluate_final(model, data, batch, alpha):
    model.eval()
    cell_idx, gene_idx, pair_feat, y = batch
    pred = model.final_forward(data, cell_idx, gene_idx, pair_feat, alpha)
    return metrics(y.cpu().numpy(), pred.cpu().numpy())


def main(
    config,
    split,
    seed,
    graph_mode,
    missing_mode,
    tab_epochs,
    residual_epochs,
    alpha_metric,
):
    set_seed(seed)

    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    data = torch.load(proc / "heterodata.pt", weights_only=False)

    if graph_mode == "shuffled":
        print("Using SHUFFLED full graph.")
        data = shuffle_graph_edges(data, seed=seed)

    elif graph_mode == "real":
        print("Using REAL full graph.")

    elif graph_mode == "bio_only":
        print("Using BIO-ONLY graph: removing cell_line → gene edges.")
        data = remove_cell_line_gene_edges(data)

    elif graph_mode == "shuffled_bio_only":
        print("Using SHUFFLED BIO-ONLY graph.")
        data = remove_cell_line_gene_edges(data)
        data = shuffle_graph_edges(data, seed=seed)

    elif graph_mode == "none":
        print("Using NO graph residual. Tabular-only control.")

    else:
        raise ValueError(f"Unknown graph_mode: {graph_mode}")

    metadata, train_batch, valid_batch, test_batch = load_all_batches(proc, cfg, split)

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        missing_mode,
    )

    print(f"Split: {split}")
    print(f"Seed: {seed}")
    print(f"Graph mode: {graph_mode}")
    print(f"Missing mode: {missing_mode}")
    print(f"Alpha metric: {alpha_metric}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    model = ResidualErrorCMOPG(
        metadata=data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    # Initialize lazy graph layers before saving/loading state.
    with torch.no_grad():
        sample_cell = train_batch[0][:2]
        sample_gene = train_batch[1][:2]
        sample_feat = train_batch[2][:2]
        _ = model.final_forward(data, sample_cell, sample_gene, sample_feat, alpha=0.0)

    # Stage 1: train tabular base.
    model = train_tabular_stage(
        model,
        train_batch,
        valid_batch,
        tab_epochs=tab_epochs,
        lr=5e-4,
    )

    tab_valid_pred = predict_tabular(model, valid_batch)
    tab_test_pred = predict_tabular(model, test_batch)

    tab_valid = metrics(valid_batch[3].cpu().numpy(), tab_valid_pred.cpu().numpy())
    tab_test = metrics(test_batch[3].cpu().numpy(), tab_test_pred.cpu().numpy())

    print("\nTABULAR-ONLY PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    if graph_mode == "none":
        best_alpha = 0.0
        alpha_table = []
        residual_valid = tab_valid
        residual_test = tab_test
        graph_residual_valid_metrics = None
        graph_residual_test_metrics = None
    else:
        # Stage 2: train graph to predict MLP residual error.
        model = train_graph_residual_on_error(
            model,
            data,
            train_batch,
            valid_batch,
            residual_epochs=residual_epochs,
            lr=3e-4,
        )

        graph_valid_pred = predict_graph_residual(model, data, valid_batch)
        graph_test_pred = predict_graph_residual(model, data, test_batch)

        residual_target_valid = valid_batch[3] - tab_valid_pred
        residual_target_test = test_batch[3] - tab_test_pred

        graph_residual_valid_metrics = metrics(
            residual_target_valid.cpu().numpy(),
            graph_valid_pred.cpu().numpy(),
        )
        graph_residual_test_metrics = metrics(
            residual_target_test.cpu().numpy(),
            graph_test_pred.cpu().numpy(),
        )

        best_alpha, best_alpha_valid_metrics, alpha_table = tune_alpha(
            y_valid=valid_batch[3],
            tab_valid_pred=tab_valid_pred,
            graph_valid_pred=graph_valid_pred,
            metric=alpha_metric,
        )

        print("\nALPHA TUNING RESULTS ON VALIDATION")
        for row in alpha_table:
            print(
                f"alpha={row['alpha']:<5} "
                f"rmse={row['rmse']:.6f} "
                f"pearson={row['pearson']:.6f} "
                f"spearman={row['spearman']:.6f}"
            )

        print(f"\nSelected alpha = {best_alpha} by validation {alpha_metric}")

        residual_valid = evaluate_final(model, data, valid_batch, alpha=best_alpha)
        residual_test = evaluate_final(model, data, test_batch, alpha=best_alpha)

    results = {
        "split": split,
        "seed": seed,
        "graph_mode": graph_mode,
        "missing_mode": missing_mode,
        "alpha_metric": alpha_metric,
        "selected_alpha": best_alpha,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "graph_residual_target_prediction": {
            "valid": graph_residual_valid_metrics,
            "test": graph_residual_test_metrics,
        },
        "residual_error_cmopg": {
            "valid": residual_valid,
            "test": residual_test,
        },
        "alpha_table": alpha_table,
    }

    out_path = outputs / (
        f"residual_error_cmopg_{split}_seed{seed}_{graph_mode}_{missing_mode}_{alpha_metric}.json"
    )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(
        model.state_dict(),
        outputs / f"residual_error_cmopg_model_{split}_seed{seed}_{graph_mode}_{missing_mode}_{alpha_metric}.pt",
    )

    print("\nFINAL RESULTS")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph_mode", default="real", choices=["real", "bio_only", "shuffled", "shuffled_bio_only", "none"])
    parser.add_argument("--missing_mode", default="full", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--alpha_metric", default="pearson", choices=["pearson", "spearman", "rmse"])

    args = parser.parse_args()

    main(
        config=args.config,
        split=args.split,
        seed=args.seed,
        graph_mode=args.graph_mode,
        missing_mode=args.missing_mode,
        tab_epochs=args.tab_epochs,
        residual_epochs=args.residual_epochs,
        alpha_metric=args.alpha_metric,
    )
