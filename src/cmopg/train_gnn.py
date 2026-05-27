import argparse
from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .utils import load_config, ensure_dirs
from .models import DependencyPredictor


def load_omics_indexed(proc, cfg):
    cell_col = cfg["columns"]["cell_line_id"]

    expr = pd.read_csv(proc / "expression.csv").set_index(cell_col)
    mut = pd.read_csv(proc / "mutation.csv").set_index(cell_col)
    cn = pd.read_csv(proc / "copy_number.csv").set_index(cell_col)

    expr = expr.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    mut = mut.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cn = cn.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return expr, mut, cn


def build_context_tables(proc, expr, mut, cn, genes):
    """
    Build safe, non-label context features.
    No dependency scores are used here.
    """

    gene_edges = pd.read_csv(proc / "gene_edges.csv")
    gene_pathway = pd.read_csv(proc / "gene_pathway_edges.csv")

    # Cell-line aggregate context.
    cell_expr_mean = expr.mean(axis=1).to_dict()
    cell_mut_burden = mut.mean(axis=1).to_dict()
    cell_cn_mean = cn.mean(axis=1).to_dict()

    # Gene aggregate context.
    expr_gene_mean = expr.reindex(columns=genes, fill_value=0.0).mean(axis=0).to_dict()
    mut_gene_freq = mut.reindex(columns=genes, fill_value=0.0).mean(axis=0).to_dict()
    cn_gene_mean = cn.reindex(columns=genes, fill_value=0.0).mean(axis=0).to_dict()

    # Graph-derived context.
    degree = {g: 0 for g in genes}
    if {"gene_a", "gene_b"}.issubset(gene_edges.columns):
        for _, r in gene_edges.iterrows():
            a = r["gene_a"]
            b = r["gene_b"]
            if a in degree:
                degree[a] += 1
            if b in degree:
                degree[b] += 1

    pathway_count = gene_pathway.groupby("gene")["pathway"].nunique().to_dict()

    context = {
        "cell_expr_mean": cell_expr_mean,
        "cell_mut_burden": cell_mut_burden,
        "cell_cn_mean": cell_cn_mean,
        "expr_gene_mean": expr_gene_mean,
        "mut_gene_freq": mut_gene_freq,
        "cn_gene_mean": cn_gene_mean,
        "degree": degree,
        "pathway_count": pathway_count,
    }

    return context


def make_lookup_matrix(df):
    values = df.to_numpy(dtype=np.float32)
    row_pos = {x: i for i, x in enumerate(df.index)}
    col_pos = {x: i for i, x in enumerate(df.columns)}
    return values, row_pos, col_pos


def gather_pair_values(values, row_pos, col_pos, rows, cols):
    out = np.zeros(len(rows), dtype=np.float32)

    for i, (r, c) in enumerate(zip(rows, cols)):
        ri = row_pos.get(r)
        ci = col_pos.get(c)
        if ri is not None and ci is not None:
            val = values[ri, ci]
            if np.isfinite(val):
                out[i] = val

    return out


def map_dict_values(d, keys):
    return np.array([float(d.get(k, 0.0)) for k in keys], dtype=np.float32)


def load_pairs(split_path, metadata, cfg, expr, mut, cn, context):
    cell_col = cfg["columns"]["cell_line_id"]
    gene_col = cfg["columns"]["gene"]

    df = pd.read_csv(split_path)

    # Keep only rows that exist in the graph metadata.
    df = df[df[cell_col].isin(metadata["cell_map"])]
    df = df[df[gene_col].isin(metadata["gene_map"])]
    df = df.dropna(subset=["dependency_score"]).copy()

    cells = df[cell_col].tolist()
    genes = df[gene_col].tolist()

    cell_idx = torch.tensor([metadata["cell_map"][c] for c in cells], dtype=torch.long)
    gene_idx = torch.tensor([metadata["gene_map"][g] for g in genes], dtype=torch.long)

    y_np = pd.to_numeric(df["dependency_score"], errors="coerce").to_numpy(dtype=np.float32)
    y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)
    y = torch.tensor(y_np, dtype=torch.float)

    expr_val, expr_r, expr_c = make_lookup_matrix(expr)
    mut_val, mut_r, mut_c = make_lookup_matrix(mut)
    cn_val, cn_r, cn_c = make_lookup_matrix(cn)

    target_expr = gather_pair_values(expr_val, expr_r, expr_c, cells, genes)
    target_mut = gather_pair_values(mut_val, mut_r, mut_c, cells, genes)
    target_cn = gather_pair_values(cn_val, cn_r, cn_c, cells, genes)

    cell_expr_mean = map_dict_values(context["cell_expr_mean"], cells)
    cell_mut_burden = map_dict_values(context["cell_mut_burden"], cells)
    cell_cn_mean = map_dict_values(context["cell_cn_mean"], cells)

    gene_expr_mean = map_dict_values(context["expr_gene_mean"], genes)
    gene_mut_freq = map_dict_values(context["mut_gene_freq"], genes)
    gene_cn_mean = map_dict_values(context["cn_gene_mean"], genes)

    string_degree = np.log1p(map_dict_values(context["degree"], genes))
    pathway_count = np.log1p(map_dict_values(context["pathway_count"], genes))

    pair_features_np = np.vstack([
        target_expr,
        target_mut,
        target_cn,
        cell_expr_mean,
        cell_mut_burden,
        cell_cn_mean,
        gene_expr_mean,
        gene_mut_freq,
        gene_cn_mean,
        string_degree,
        pathway_count,
    ]).T.astype(np.float32)

    pair_features_np = np.nan_to_num(pair_features_np, nan=0.0, posinf=0.0, neginf=0.0)

    return cell_idx, gene_idx, torch.tensor(pair_features_np, dtype=torch.float), y


def standardize_pair_features(train_batch, valid_batch, test_batch):
    train_cell, train_gene, train_feat, train_y = train_batch
    valid_cell, valid_gene, valid_feat, valid_y = valid_batch
    test_cell, test_gene, test_feat, test_y = test_batch

    mean = train_feat.mean(dim=0, keepdim=True)
    std = train_feat.std(dim=0, keepdim=True) + 1e-6

    train_feat = (train_feat - mean) / std
    valid_feat = (valid_feat - mean) / std
    test_feat = (test_feat - mean) / std

    train_feat = torch.nan_to_num(train_feat, nan=0.0, posinf=0.0, neginf=0.0)
    valid_feat = torch.nan_to_num(valid_feat, nan=0.0, posinf=0.0, neginf=0.0)
    test_feat = torch.nan_to_num(test_feat, nan=0.0, posinf=0.0, neginf=0.0)

    return (
        (train_cell, train_gene, train_feat, train_y),
        (valid_cell, valid_gene, valid_feat, valid_y),
        (test_cell, test_gene, test_feat, test_y),
    )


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
def evaluate(model, data, batch):
    model.eval()
    cell_idx, gene_idx, pair_feat, y = batch
    pred = model(data, cell_idx, gene_idx, pair_feat)
    return metrics(y.cpu().numpy(), pred.cpu().numpy())


def main(config, split="zero_shot_gene"):
    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    data = torch.load(proc / "heterodata.pt", weights_only=False)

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

    train_batch, valid_batch, test_batch = standardize_pair_features(train_batch, valid_batch, test_batch)

    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    model = DependencyPredictor(
        data.metadata(),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        pair_feat_dim=train_batch[2].shape[1],
        tab_hidden=128,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=min(float(cfg["model"]["lr"]), 5e-4),
        weight_decay=float(cfg["model"]["weight_decay"]),
    )

    epochs = int(cfg["model"]["epochs"])
    best_valid = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()

        cell_idx, gene_idx, pair_feat, y = train_batch

        opt.zero_grad()
        pred = model(data, cell_idx, gene_idx, pair_feat)
        loss = F.mse_loss(pred, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        opt.step()

        valid_metrics = evaluate(model, data, valid_batch)

        if valid_metrics["rmse"] < best_valid:
            best_valid = valid_metrics["rmse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"epoch={epoch:03d} loss={loss.item():.4f} valid_rmse={valid_metrics['rmse']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    results = {
        "split": split,
        "valid": evaluate(model, data, valid_batch),
        "test": evaluate(model, data, test_batch),
    }

    out_path = outputs / f"gnn_results_{split}.json"

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(model.state_dict(), outputs / f"cmopg_dependency_model_{split}.pt")

    print(json.dumps(results, indent=2))
    print(f"Saved model and results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    args = parser.parse_args()
    main(args.config, args.split)
