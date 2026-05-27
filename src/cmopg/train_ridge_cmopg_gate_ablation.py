import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .utils import load_config, ensure_dirs
from .train_residual_cmopg import (
    ResidualCMOPG,
    load_all_batches,
    train_tabular_stage,
)
from .train_residual_ablation import (
    MISSING_MAP,
    set_seed,
    apply_missing_mode,
    remove_gene_graph_stats,
)
from .train_local_reaction_matched import (
    prepare_graph,
    build_local_gene_features_specific,
    make_local_input,
    tabular_predict,
)
from .train_gated_fusion_filtered import (
    train_gated_fusion,
    select_pareto_alpha,
)


def clean_x(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e6, 1e6)
    return x


def clean_y(y):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    y = np.nan_to_num(
        y,
        nan=float(np.nanmedian(y)),
        posinf=float(np.nanmax(y)),
        neginf=float(np.nanmin(y)),
    )
    return y


def regression_metrics(y, p):
    y = clean_y(y)
    p = clean_y(p)

    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
        "spearman": float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
    }


def rank_lower_is_better(values):
    return pd.Series(values).rank(method="min", ascending=True).astype(int).to_numpy()


def ndcg_at_k(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    if len(y_true) == 0:
        return np.nan

    k = min(int(k), len(y_true))

    order = np.argsort(pred)[:k]

    # Lower dependency score = stronger dependency.
    rel = y_true.max() - y_true
    rel = np.maximum(rel, 0.0)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[order] * discounts))

    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))

    return np.nan if idcg <= 1e-12 else dcg / idcg


def topk_metrics_for_cell(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    if len(y_true) == 0:
        return {
            "precision": np.nan,
            "jaccard": np.nan,
            "ndcg": np.nan,
        }

    k = min(int(k), len(y_true))

    true_top = set(np.argsort(y_true)[:k])
    pred_top = set(np.argsort(pred)[:k])

    hits = len(true_top & pred_top)
    union = len(true_top | pred_top)

    return {
        "precision": hits / k,
        "jaccard": hits / union if union else np.nan,
        "ndcg": ndcg_at_k(y_true, pred, k),
    }


def cellwise_topk_metrics(df, pred_col, ks):
    rows = []

    for _, g in df.groupby("cell_idx"):
        if len(g) < 2:
            continue

        y = g["y_true"].to_numpy()
        p = g[pred_col].to_numpy()

        row = {
            "cell_spearman": float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
            "cell_pearson": float(pearsonr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
        }

        for k in ks:
            m = topk_metrics_for_cell(y, p, k)
            row[f"precision@{k}"] = m["precision"]
            row[f"jaccard@{k}"] = m["jaccard"]
            row[f"ndcg@{k}"] = m["ndcg"]

        rows.append(row)

    out = pd.DataFrame(rows)

    if out.empty:
        return {}

    return {c: float(out[c].mean()) for c in out.columns}


def all_metrics(df, pred_col, ks):
    y = df["y_true"].to_numpy()
    p = df[pred_col].to_numpy()

    out = regression_metrics(y, p)
    out.update(cellwise_topk_metrics(df, pred_col, ks))

    return out


def select_lambda(df_valid, base_col, delta_col, lambdas, select_metric, ks):
    records = []

    for lam in lambdas:
        tmp = df_valid.copy()
        tmp["candidate_pred"] = tmp[base_col] + float(lam) * tmp[delta_col]

        m = all_metrics(tmp, "candidate_pred", ks)

        if select_metric not in m:
            raise RuntimeError(f"Metric {select_metric} not found. Available: {list(m.keys())}")

        score = m[select_metric]

        records.append({
            "lambda": float(lam),
            "score": float(score),
            **m,
        })

    tab = pd.DataFrame(records)

    # Select highest validation metric.
    # Tie-breaker: prefer smaller absolute lambda, then smaller positive lambda.
    tab["abs_lambda"] = tab["lambda"].abs()
    tab = tab.sort_values(
        ["score", "abs_lambda", "lambda"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    best_lambda = float(tab.loc[0, "lambda"])

    return best_lambda, tab


def select_lineage_lambdas(
    df_valid,
    base_col,
    delta_col,
    lambdas,
    select_metric,
    ks,
    min_cells,
    min_pairs,
):
    lineage_lambdas = {}
    lineage_tables = {}

    for lineage, g in df_valid.groupby("lineage"):
        if lineage == "UNKNOWN":
            continue

        if g["cell_idx"].nunique() < min_cells:
            continue

        if len(g) < min_pairs:
            continue

        lam, tab = select_lambda(
            g,
            base_col=base_col,
            delta_col=delta_col,
            lambdas=lambdas,
            select_metric=select_metric,
            ks=ks,
        )

        lineage_lambdas[lineage] = lam
        lineage_tables[lineage] = tab.to_dict("records")

    return lineage_lambdas, lineage_tables


def apply_lineage_lambda(df, base_col, delta_col, lineage_lambdas, default_lambda=0.0):
    lam = df["lineage"].map(lineage_lambdas).fillna(float(default_lambda)).astype(float)
    return df[base_col].to_numpy() + lam.to_numpy() * df[delta_col].to_numpy(), lam.to_numpy()


@torch.no_grad()
def predict_gated_pareto(model, x_bio, x_nr, base_pred, alpha):
    model.eval()

    raw_pred, residual, gate, scale = model(x_bio, x_nr, base_pred)

    base = base_pred.reshape(-1)
    pred = base + float(alpha) * (raw_pred.reshape(-1) - base)

    return (
        pred.detach().cpu().numpy().reshape(-1),
        gate.detach().cpu().numpy().reshape(-1),
        float(scale.detach().cpu().item()),
    )



@torch.no_grad()
def predict_gate_branch_ablation(model, x_bio, x_nr, base_pred, alpha):
    """
    Branch-specific gate ablation.

    This version is robust to the actual GatedFusionResidual implementation:
    it obtains the learned residual scale from model.forward(), instead of
    assuming the model has an attribute named residual_scale.
    """
    model.eval()

    base = base_pred.reshape(-1).float()

    # Call the model once to obtain the learned scale from the real forward path.
    _, _, _, scale = model(x_bio, x_nr, base_pred)

    if not torch.is_tensor(scale):
        scale_t = torch.tensor(float(scale), dtype=base.dtype, device=base.device)
    else:
        scale_t = scale.to(device=base.device, dtype=base.dtype)

    # Recompute branch residuals directly from the two expert branches.
    bio_r = model.bio_branch(x_bio.float()).squeeze(-1)
    nr_r = model.nr_branch(x_nr.float()).squeeze(-1)

    base_col = base_pred.reshape(-1, 1).float()
    gate_input = torch.cat([x_bio.float(), x_nr.float(), base_col], dim=1)
    gate = torch.sigmoid(model.gate_net(gate_input)).squeeze(-1)

    gated_residual = scale_t * (gate * bio_r + (1.0 - gate) * nr_r)
    bio_residual = scale_t * bio_r
    nr_residual = scale_t * nr_r
    ungated_avg_residual = scale_t * 0.5 * (bio_r + nr_r)

    out = {
        "gated_pred": base + float(alpha) * gated_residual,
        "bio_only_pred": base + float(alpha) * bio_residual,
        "nr_only_pred": base + float(alpha) * nr_residual,
        "ungated_avg_pred": base + float(alpha) * ungated_avg_residual,
        "gated_residual": gated_residual,
        "bio_residual": bio_residual,
        "nr_residual": nr_residual,
        "ungated_avg_residual": ungated_avg_residual,
        "gate": gate,
    }

    final = {}
    for k, v in out.items():
        final[k] = v.detach().cpu().numpy().reshape(-1)

    # Store scale as a scalar if scalar, otherwise mean scale.
    if torch.is_tensor(scale_t):
        if scale_t.ndim == 0:
            final["scale"] = float(scale_t.detach().cpu().item())
        else:
            final["scale"] = float(scale_t.detach().cpu().mean().item())
    else:
        final["scale"] = float(scale_t)

    return final



def train_stable_ridge(
    x_train,
    y_train,
    x_valid,
    y_valid,
    seed,
    max_train,
    alphas,
    select_metric,
):
    rng = np.random.default_rng(seed)

    x_train = clean_x(x_train)
    y_train = clean_y(y_train)
    x_valid = clean_x(x_valid)
    y_valid = clean_y(y_valid)

    if max_train and len(x_train) > max_train:
        idx = rng.choice(len(x_train), size=max_train, replace=False)
        x_fit = x_train[idx]
        y_fit = y_train[idx]
    else:
        x_fit = x_train
        y_fit = y_train

    best = None
    alpha_rows = []

    for alpha in alphas:
        model = make_pipeline(
            VarianceThreshold(threshold=0.0),
            StandardScaler(),
            Ridge(alpha=float(alpha), solver="lsqr", max_iter=10000),
        )

        model.fit(x_fit, y_fit)

        pv = clean_y(model.predict(x_valid))
        mv = regression_metrics(y_valid, pv)

        if select_metric == "spearman":
            score = mv["spearman"]
        elif select_metric == "pearson":
            score = mv["pearson"]
        elif select_metric == "rmse":
            score = -mv["rmse"]
        else:
            raise ValueError(select_metric)

        alpha_rows.append({
            "alpha": float(alpha),
            "score": float(score),
            **mv,
        })

        if best is None or score > best["score"]:
            best = {
                "alpha": float(alpha),
                "score": float(score),
                "valid": mv,
                "model": model,
            }

    return best, alpha_rows


def split_names(proc, split, part, n_expected):
    p = proc / f"splits_{split}" / f"{part}.csv"

    if not p.exists():
        return [""] * n_expected, [""] * n_expected

    df = pd.read_csv(p)

    if len(df) != n_expected:
        return [""] * n_expected, [""] * n_expected

    return df["DepMap_ID"].astype(str).tolist(), df["gene"].astype(str).tolist()


def attach_lineage(df, metadata_path, meta_cell_col, lineage_col):
    meta = pd.read_csv(metadata_path)

    keep = [meta_cell_col, lineage_col]
    if "OncotreePrimaryDisease" in meta.columns:
        keep.append("OncotreePrimaryDisease")

    meta = meta[keep].copy()
    meta[meta_cell_col] = meta[meta_cell_col].astype(str)

    df = df.merge(
        meta,
        left_on="cell_name",
        right_on=meta_cell_col,
        how="left",
    )

    df["lineage"] = df[lineage_col].fillna("UNKNOWN")

    if "OncotreePrimaryDisease" in df.columns:
        df["primary_disease"] = df["OncotreePrimaryDisease"].fillna("UNKNOWN")
    else:
        df["primary_disease"] = "UNKNOWN"

    return df


def make_prediction_df(
    batch,
    proc,
    split,
    part,
    ridge_pred,
    neural_pred,
    gated_pred,
    gated_gate,
    pareto_alpha,
    lineage_metadata,
    meta_cell_col,
    lineage_col,
):
    n = len(batch[3])

    cell_names, gene_names = split_names(proc, split, part, n)

    df = pd.DataFrame({
        "cell_idx": batch[0].detach().cpu().numpy().reshape(-1),
        "gene_idx": batch[1].detach().cpu().numpy().reshape(-1),
        "cell_name": cell_names,
        "gene_name": gene_names,
        "y_true": batch[3].detach().cpu().numpy().reshape(-1),
        "ridge_pred": clean_y(ridge_pred),
        "neural_tabular_pred": clean_y(neural_pred),
        "gated_pareto_pred": clean_y(gated_pred),
        "gated_pareto_gate": gated_gate,
        "gated_pareto_alpha": float(pareto_alpha),
    })

    df["bio_delta"] = df["gated_pareto_pred"] - df["neural_tabular_pred"]

    df = attach_lineage(
        df,
        metadata_path=lineage_metadata,
        meta_cell_col=meta_cell_col,
        lineage_col=lineage_col,
    )

    return df


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    ks = [int(x) for x in args.ks.split(",")]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    ridge_alphas = [float(x) for x in args.ridge_alphas.split(",")]

    raw_data = torch.load(proc / "heterodata.pt", weights_only=False)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(
        proc,
        cfg,
        args.split,
    )

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        args.missing_mode,
    )

    print("=" * 100)
    print("RIDGE-CMOPG RERANKER")
    print("=" * 100)
    print(f"Seed: {args.seed}")
    print(f"Split: {args.split}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Selection metric for λ: {args.lambda_select_metric}")
    print(f"Lambda grid: {lambdas}")
    print(f"Ridge alphas: {ridge_alphas}")

    # ------------------------------------------------------------
    # Stage 1: stable Ridge anchor
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: Ridge anchor")
    print("=" * 100)

    x_train_np = train_batch[2].detach().cpu().numpy()
    y_train_np = train_batch[3].detach().cpu().numpy()

    x_valid_np = valid_batch[2].detach().cpu().numpy()
    y_valid_np = valid_batch[3].detach().cpu().numpy()

    x_test_np = test_batch[2].detach().cpu().numpy()
    y_test_np = test_batch[3].detach().cpu().numpy()

    ridge_best, ridge_alpha_table = train_stable_ridge(
        x_train=x_train_np,
        y_train=y_train_np,
        x_valid=x_valid_np,
        y_valid=y_valid_np,
        seed=args.seed,
        max_train=args.ridge_max_train,
        alphas=ridge_alphas,
        select_metric=args.ridge_select_metric,
    )

    ridge_model = ridge_best["model"]

    ridge_valid = clean_y(ridge_model.predict(clean_x(x_valid_np)))
    ridge_test = clean_y(ridge_model.predict(clean_x(x_test_np)))

    print("Best Ridge alpha:", ridge_best["alpha"])
    print("Ridge valid:", regression_metrics(y_valid_np, ridge_valid))
    print("Ridge test:", regression_metrics(y_test_np, ridge_test))

    # ------------------------------------------------------------
    # Stage 2: matched neural tabular + C-MOPG gated expert
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: Neural tabular + C-MOPG GatedFusion-Pareto")
    print("=" * 100)

    base_data = prepare_graph(
        raw_data,
        "local_bio_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    if args.missing_mode == "no_graph_stats":
        base_data = remove_gene_graph_stats(base_data)

    base_model = ResidualCMOPG(
        metadata=base_data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    base_model.eval()
    with torch.no_grad():
        _ = base_model(
            base_data,
            train_batch[0][:2],
            train_batch[1][:2],
            train_batch[2][:2],
            use_graph=True,
        )

    base_model = train_tabular_stage(
        base_model,
        train_batch,
        valid_batch,
        tab_epochs=args.tab_epochs,
        lr=5e-4,
    )

    neural_train = tabular_predict(base_model, base_data, train_batch)
    neural_valid = tabular_predict(base_model, base_data, valid_batch)
    neural_test = tabular_predict(base_model, base_data, test_batch)

    bio_data = prepare_graph(
        raw_data,
        "local_bio_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    nr_data = prepare_graph(
        raw_data,
        "local_no_reaction_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    if args.missing_mode == "no_graph_stats":
        bio_data = remove_gene_graph_stats(bio_data)
        nr_data = remove_gene_graph_stats(nr_data)

    bio_gene_x = build_local_gene_features_specific(bio_data)
    nr_gene_x = build_local_gene_features_specific(nr_data)

    x_bio_train = make_local_input(train_batch[2], train_batch[1], bio_gene_x, neural_train)
    x_bio_valid = make_local_input(valid_batch[2], valid_batch[1], bio_gene_x, neural_valid)
    x_bio_test = make_local_input(test_batch[2], test_batch[1], bio_gene_x, neural_test)

    x_nr_train = make_local_input(train_batch[2], train_batch[1], nr_gene_x, neural_train)
    x_nr_valid = make_local_input(valid_batch[2], valid_batch[1], nr_gene_x, neural_valid)
    x_nr_test = make_local_input(test_batch[2], test_batch[1], nr_gene_x, neural_test)

    gated = train_gated_fusion(
        x_bio_train=x_bio_train,
        x_nr_train=x_nr_train,
        y_train=train_batch[3],
        base_train=neural_train,
        x_bio_valid=x_bio_valid,
        x_nr_valid=x_nr_valid,
        y_valid=valid_batch[3],
        base_valid=neural_valid,
        x_bio_test=x_bio_test,
        x_nr_test=x_nr_test,
        y_test=test_batch[3],
        base_test=neural_test,
        residual_epochs=args.residual_epochs,
        select_metric=args.gated_select_metric,
        seed=args.seed,
    )

    gated_model = gated["model"]

    pareto_alpha, pareto_table = select_pareto_alpha(
        gated_model,
        x_bio_valid,
        x_nr_valid,
        neural_valid,
        valid_batch[3],
        epsilon=args.pareto_epsilon,
    )

    gated_valid, gate_valid, scale_valid = predict_gated_pareto(
        gated_model,
        x_bio_valid,
        x_nr_valid,
        neural_valid,
        alpha=pareto_alpha,
    )

    gated_test, gate_test, scale_test = predict_gated_pareto(
        gated_model,
        x_bio_test,
        x_nr_test,
        neural_test,
        alpha=pareto_alpha,
    )

    print("Pareto alpha:", pareto_alpha)
    print("Neural tabular test:", regression_metrics(y_test_np, neural_test.detach().cpu().numpy()))
    print("Gated Pareto test:", regression_metrics(y_test_np, gated_test))

    # Branch-specific ablation predictions.
    branch_valid = predict_gate_branch_ablation(
        gated_model,
        x_bio_valid,
        x_nr_valid,
        neural_valid,
        alpha=pareto_alpha,
    )

    branch_test = predict_gate_branch_ablation(
        gated_model,
        x_bio_test,
        x_nr_test,
        neural_test,
        alpha=pareto_alpha,
    )

    # ------------------------------------------------------------
    # Stage 3: Build validation/test frames
    # ------------------------------------------------------------
    df_valid = make_prediction_df(
        valid_batch,
        proc,
        args.split,
        "valid",
        ridge_pred=ridge_valid,
        neural_pred=neural_valid.detach().cpu().numpy().reshape(-1),
        gated_pred=gated_valid,
        gated_gate=gate_valid,
        pareto_alpha=pareto_alpha,
        lineage_metadata=args.metadata,
        meta_cell_col=args.meta_cell_col,
        lineage_col=args.lineage_col,
    )

    df_test = make_prediction_df(
        test_batch,
        proc,
        args.split,
        "test",
        ridge_pred=ridge_test,
        neural_pred=neural_test.detach().cpu().numpy().reshape(-1),
        gated_pred=gated_test,
        gated_gate=gate_test,
        pareto_alpha=pareto_alpha,
        lineage_metadata=args.metadata,
        meta_cell_col=args.meta_cell_col,
        lineage_col=args.lineage_col,
    )

    # Add branch-specific C-MOPG predictions and residuals for gate ablation.
    for name in [
        "gated_pred",
        "bio_only_pred",
        "nr_only_pred",
        "ungated_avg_pred",
        "gated_residual",
        "bio_residual",
        "nr_residual",
        "ungated_avg_residual",
    ]:
        df_valid[f"branch_{name}"] = branch_valid[name]
        df_test[f"branch_{name}"] = branch_test[name]

    df_valid["branch_gate"] = branch_valid["gate"]
    df_test["branch_gate"] = branch_test["gate"]
    df_valid["branch_scale"] = branch_valid["scale"]
    df_test["branch_scale"] = branch_test["scale"]

    # These are residuals relative to neural tabular. They will be applied on top of Ridge.
    df_valid["delta_gated"] = df_valid["branch_gated_pred"] - df_valid["neural_tabular_pred"]
    df_test["delta_gated"] = df_test["branch_gated_pred"] - df_test["neural_tabular_pred"]

    df_valid["delta_bio_only"] = df_valid["branch_bio_only_pred"] - df_valid["neural_tabular_pred"]
    df_test["delta_bio_only"] = df_test["branch_bio_only_pred"] - df_test["neural_tabular_pred"]

    df_valid["delta_nr_only"] = df_valid["branch_nr_only_pred"] - df_valid["neural_tabular_pred"]
    df_test["delta_nr_only"] = df_test["branch_nr_only_pred"] - df_test["neural_tabular_pred"]

    df_valid["delta_ungated_avg"] = df_valid["branch_ungated_avg_pred"] - df_valid["neural_tabular_pred"]
    df_test["delta_ungated_avg"] = df_test["branch_ungated_avg_pred"] - df_test["neural_tabular_pred"]

    # ------------------------------------------------------------
    # Stage 4: Select λ on validation only
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 3: Validation-only λ selection")
    print("=" * 100)

    global_lambda, global_lambda_table = select_lambda(
        df_valid,
        base_col="ridge_pred",
        delta_col="bio_delta",
        lambdas=lambdas,
        select_metric=args.lambda_select_metric,
        ks=ks,
    )

    print("Selected global λ:", global_lambda)

    lineage_lambdas, lineage_lambda_tables = select_lineage_lambdas(
        df_valid,
        base_col="ridge_pred",
        delta_col="bio_delta",
        lambdas=lambdas,
        select_metric=args.lambda_select_metric,
        ks=ks,
        min_cells=args.min_lineage_cells,
        min_pairs=args.min_lineage_pairs,
    )

    print("Selected lineage λ count:", len(lineage_lambdas))
    print("Nonzero lineage λ:")
    for lin, lam in sorted(lineage_lambdas.items()):
        if abs(lam) > 1e-12:
            print(f"  {lin}: {lam}")

    # Gate/expert ablation: validation-selected global λ for each residual type.
    ablation_delta_cols = {
        "ridge_cmopg_ablate_gated": "delta_gated",
        "ridge_cmopg_ablate_bio_only": "delta_bio_only",
        "ridge_cmopg_ablate_nr_only": "delta_nr_only",
        "ridge_cmopg_ablate_ungated_avg": "delta_ungated_avg",
    }

    ablation_lambdas = {}
    ablation_lambda_tables = {}

    for ab_name, dcol in ablation_delta_cols.items():
        lam, tab = select_lambda(
            df_valid,
            base_col="ridge_pred",
            delta_col=dcol,
            lambdas=lambdas,
            select_metric=args.lambda_select_metric,
            ks=ks,
        )
        ablation_lambdas[ab_name] = lam
        ablation_lambda_tables[ab_name] = tab.to_dict("records")
        print(f"Selected ablation λ for {ab_name}: {lam}")

    # ------------------------------------------------------------
    # Stage 5: Apply to test once
    # ------------------------------------------------------------
    df_test["ridge_cmopg_global_pred"] = (
        df_test["ridge_pred"] + float(global_lambda) * df_test["bio_delta"]
    )

    lineage_pred, lineage_lam_used = apply_lineage_lambda(
        df_test,
        base_col="ridge_pred",
        delta_col="bio_delta",
        lineage_lambdas=lineage_lambdas,
        default_lambda=args.default_lineage_lambda,
    )

    df_test["ridge_cmopg_lineage_pred"] = lineage_pred
    df_test["lineage_lambda_used"] = lineage_lam_used

    # Apply ablation residuals to Ridge on test using validation-selected λ.
    for ab_name, dcol in ablation_delta_cols.items():
        df_test[f"{ab_name}_pred"] = (
            df_test["ridge_pred"] + float(ablation_lambdas[ab_name]) * df_test[dcol]
        )

    model_cols = {
        "ridge": "ridge_pred",
        "neural_tabular": "neural_tabular_pred",
        "gated_pareto": "gated_pareto_pred",
        "ridge_cmopg_global": "ridge_cmopg_global_pred",
        "ridge_cmopg_lineage": "ridge_cmopg_lineage_pred",
        "ridge_cmopg_ablate_gated": "ridge_cmopg_ablate_gated_pred",
        "ridge_cmopg_ablate_bio_only": "ridge_cmopg_ablate_bio_only_pred",
        "ridge_cmopg_ablate_nr_only": "ridge_cmopg_ablate_nr_only_pred",
        "ridge_cmopg_ablate_ungated_avg": "ridge_cmopg_ablate_ungated_avg_pred",
    }

    test_metrics = {}
    for model_name, col in model_cols.items():
        test_metrics[model_name] = all_metrics(df_test, col, ks)

    print("\nTEST METRICS")
    print("-" * 100)
    for model_name, m in test_metrics.items():
        print(model_name)
        for key in ["rmse", "pearson", "spearman"] + [f"precision@{k}" for k in ks] + [f"jaccard@{k}" for k in ks] + [f"ndcg@{k}" for k in ks]:
            if key in m:
                print(f"  {key}: {m[key]:.6f}")

    out_json = outputs / (
        f"ridge_cmopg_gate_ablation_seed{args.seed}_{args.split}_{args.missing_mode}_{args.lambda_select_metric}.json"
    )

    result = {
        "seed": args.seed,
        "split": args.split,
        "missing_mode": args.missing_mode,
        "ks": ks,
        "lambda_grid": lambdas,
        "lambda_select_metric": args.lambda_select_metric,
        "ridge_select_metric": args.ridge_select_metric,
        "gated_select_metric": args.gated_select_metric,
        "ridge_best_alpha": ridge_best["alpha"],
        "ridge_alpha_table": ridge_alpha_table,
        "pareto_alpha": pareto_alpha,
        "pareto_table": pareto_table,
        "global_lambda": global_lambda,
        "global_lambda_table": global_lambda_table.to_dict("records"),
        "lineage_lambdas": lineage_lambdas,
        "lineage_lambda_tables": lineage_lambda_tables,
        "ablation_lambdas": ablation_lambdas,
        "ablation_lambda_tables": ablation_lambda_tables,
        "test_metrics": test_metrics,
        "selected_lineage_count": len(lineage_lambdas),
        "default_lineage_lambda": args.default_lineage_lambda,
    }

    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    out_csv = outputs / (
        f"ridge_cmopg_gate_ablation_predictions_seed{args.seed}_{args.split}_{args.missing_mode}_{args.lambda_select_metric}.csv"
    )

    df_test.to_csv(out_csv, index=False)

    print("\nSaved:")
    print(" -", out_json)
    print(" -", out_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))

    parser.add_argument("--metadata", default="data/raw/Model.csv")
    parser.add_argument("--meta_cell_col", default="ModelID")
    parser.add_argument("--lineage_col", default="OncotreeLineage")

    parser.add_argument("--ridge_max_train", type=int, default=300000)
    parser.add_argument("--ridge_alphas", default="0.01,0.1,1,10,100,1000")
    parser.add_argument("--ridge_select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])

    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--gated_select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])
    parser.add_argument("--pareto_epsilon", type=float, default=0.00025)

    parser.add_argument("--ks", default="10,20,50")
    parser.add_argument("--lambdas", default="0,0.05,0.1,0.2,0.3,0.4,0.5,0.75,1.0")
    parser.add_argument("--lambda_select_metric", default="ndcg@20")
    parser.add_argument("--default_lineage_lambda", type=float, default=0.0)
    parser.add_argument("--min_lineage_cells", type=int, default=10)
    parser.add_argument("--min_lineage_pairs", type=int, default=5000)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
