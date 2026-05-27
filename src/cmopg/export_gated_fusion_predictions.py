import argparse
import json
from pathlib import Path

import pandas as pd
import torch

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
    metrics,
)
from .train_gated_fusion_filtered import (
    train_gated_fusion,
    select_pareto_alpha,
)


def _bincount(values, minlength):
    if values.numel() == 0:
        return torch.zeros(minlength, dtype=torch.float)
    return torch.bincount(values.long().cpu(), minlength=minlength).float()


def build_gene_coverage_table(data):
    """
    Builds simple gene-level graph coverage features.
    These are used later for subset analysis.
    """
    num_genes = data["gene"].x.size(0)

    ppi_degree = torch.zeros(num_genes, dtype=torch.float)
    pathway_count = torch.zeros(num_genes, dtype=torch.float)
    reaction_count = torch.zeros(num_genes, dtype=torch.float)
    co_reaction_mass = torch.zeros(num_genes, dtype=torch.float)

    for etype in [
        ("gene", "interacts", "gene"),
        ("gene", "rev_interacts", "gene"),
    ]:
        if etype in data.edge_types and data[etype].edge_index.numel() > 0:
            ei = data[etype].edge_index.long().cpu()
            ppi_degree += _bincount(ei[0], num_genes)
            ppi_degree += _bincount(ei[1], num_genes)

    if ("gene", "in_pathway", "pathway") in data.edge_types:
        ei = data["gene", "in_pathway", "pathway"].edge_index.long().cpu()
        if ei.numel() > 0:
            pathway_count += _bincount(ei[0], num_genes)

    if "reaction" in data.node_types:
        num_reactions = data["reaction"].x.size(0)
    else:
        num_reactions = 0

    reaction_gene_count = torch.zeros(num_reactions, dtype=torch.float)

    if num_reactions > 0 and ("gene", "participates_in_reaction", "reaction") in data.edge_types:
        ge = data["gene", "participates_in_reaction", "reaction"].edge_index.long().cpu()

        if ge.numel() > 0:
            reaction_gene_count = _bincount(ge[1], num_reactions)
            reaction_count = _bincount(ge[0], num_genes)

            for i in range(ge.size(1)):
                g = int(ge[0, i])
                r = int(ge[1, i])
                co_reaction_mass[g] += max(float(reaction_gene_count[r]) - 1.0, 0.0)

    gene_norm = data["gene"].x.float().cpu().norm(dim=1)

    df = pd.DataFrame({
        "gene_idx": list(range(num_genes)),
        "ppi_degree": ppi_degree.numpy(),
        "pathway_count": pathway_count.numpy(),
        "reaction_count": reaction_count.numpy(),
        "co_reaction_mass": co_reaction_mass.numpy(),
        "gene_feature_norm": gene_norm.numpy(),
    })

    df["has_reaction"] = (df["reaction_count"] > 0).astype(int)
    df["has_pathway"] = (df["pathway_count"] > 0).astype(int)
    df["total_graph_coverage"] = (
        df["ppi_degree"]
        + df["pathway_count"]
        + df["reaction_count"]
        + df["co_reaction_mass"]
    )

    return df


def try_get_names(metadata, key_candidates, n_expected):
    """
    Best-effort name extraction from metadata.
    If not found, return blank strings.
    """
    if metadata is None:
        return [""] * n_expected

    if isinstance(metadata, dict):
        for key in key_candidates:
            if key in metadata:
                vals = metadata[key]
                try:
                    vals = list(vals)
                    if len(vals) >= n_expected:
                        return [str(x) for x in vals[:n_expected]]
                except Exception:
                    pass

    for key in key_candidates:
        if hasattr(metadata, key):
            vals = getattr(metadata, key)
            try:
                vals = list(vals)
                if len(vals) >= n_expected:
                    return [str(x) for x in vals[:n_expected]]
            except Exception:
                pass

    return [""] * n_expected


@torch.no_grad()
def predict_gated(model, x_bio, x_nr, base_pred, alpha=1.0):
    model.eval()
    raw_pred, residual, gate, scale = model(x_bio, x_nr, base_pred)

    base = base_pred.reshape(-1)
    pred = base + float(alpha) * (raw_pred.reshape(-1) - base)

    return (
        pred.detach().cpu(),
        gate.detach().cpu(),
        torch.ones_like(base.detach().cpu()) * float(scale.detach().cpu().item()),
    )


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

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
    print("EXPORTING C-MOPG-GATEDFUSION PREDICTIONS")
    print("=" * 100)
    print(f"Seed: {args.seed}")
    print(f"Split: {args.split}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")

    # ------------------------------------------------------------
    # Stage 1: matched tabular baseline
    # ------------------------------------------------------------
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

    base_train = tabular_predict(base_model, base_data, train_batch)
    base_valid = tabular_predict(base_model, base_data, valid_batch)
    base_test = tabular_predict(base_model, base_data, test_batch)

    tab_test_metrics = metrics(
        test_batch[3].cpu().numpy(),
        base_test.cpu().numpy(),
    )

    print("\nTabular test metrics:")
    print(json.dumps(tab_test_metrics, indent=2))

    # ------------------------------------------------------------
    # Stage 2: gated fusion expert
    # ------------------------------------------------------------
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

    x_bio_train = make_local_input(train_batch[2], train_batch[1], bio_gene_x, base_train)
    x_bio_valid = make_local_input(valid_batch[2], valid_batch[1], bio_gene_x, base_valid)
    x_bio_test = make_local_input(test_batch[2], test_batch[1], bio_gene_x, base_test)

    x_nr_train = make_local_input(train_batch[2], train_batch[1], nr_gene_x, base_train)
    x_nr_valid = make_local_input(valid_batch[2], valid_batch[1], nr_gene_x, base_valid)
    x_nr_test = make_local_input(test_batch[2], test_batch[1], nr_gene_x, base_test)

    trained = train_gated_fusion(
        x_bio_train=x_bio_train,
        x_nr_train=x_nr_train,
        y_train=train_batch[3],
        base_train=base_train,
        x_bio_valid=x_bio_valid,
        x_nr_valid=x_nr_valid,
        y_valid=valid_batch[3],
        base_valid=base_valid,
        x_bio_test=x_bio_test,
        x_nr_test=x_nr_test,
        y_test=test_batch[3],
        base_test=base_test,
        residual_epochs=args.residual_epochs,
        select_metric=args.select_metric,
        seed=args.seed,
    )

    model = trained["model"]

    pareto_alpha, alpha_table = select_pareto_alpha(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        valid_batch[3],
        epsilon=args.pareto_epsilon,
    )

    raw_pred, raw_gate, raw_scale = predict_gated(
        model,
        x_bio_test,
        x_nr_test,
        base_test,
        alpha=1.0,
    )

    pareto_pred, pareto_gate, pareto_scale = predict_gated(
        model,
        x_bio_test,
        x_nr_test,
        base_test,
        alpha=pareto_alpha,
    )

    # ------------------------------------------------------------
    # Coverage features
    # ------------------------------------------------------------
    coverage = build_gene_coverage_table(bio_data)

    cell_idx = test_batch[0].detach().cpu().numpy().reshape(-1)
    gene_idx = test_batch[1].detach().cpu().numpy().reshape(-1)

    num_cells = int(max(cell_idx)) + 1 if len(cell_idx) else 0
    num_genes = int(max(gene_idx)) + 1 if len(gene_idx) else 0

    cell_names = try_get_names(
        metadata,
        ["cell_names", "cell_ids", "cells", "cell_lines", "depmap_ids"],
        num_cells,
    )

    gene_names = try_get_names(
        metadata,
        ["gene_names", "gene_ids", "genes", "target_genes"],
        num_genes,
    )

    df = pd.DataFrame({
        "seed": args.seed,
        "cell_idx": cell_idx,
        "gene_idx": gene_idx,
        "cell_name": [cell_names[i] if i < len(cell_names) else "" for i in cell_idx],
        "gene_name": [gene_names[i] if i < len(gene_names) else "" for i in gene_idx],
        "y_true": test_batch[3].detach().cpu().numpy().reshape(-1),
        "tabular_pred": base_test.detach().cpu().numpy().reshape(-1),
        "gated_fusion_raw_pred": raw_pred.numpy().reshape(-1),
        "gated_fusion_pareto_pred": pareto_pred.numpy().reshape(-1),
        "gated_fusion_raw_gate": raw_gate.numpy().reshape(-1),
        "gated_fusion_pareto_gate": pareto_gate.numpy().reshape(-1),
        "gated_fusion_pareto_alpha": float(pareto_alpha),
    })

    df = df.merge(coverage, on="gene_idx", how="left")

    for col in [
        "ppi_degree",
        "pathway_count",
        "reaction_count",
        "co_reaction_mass",
        "gene_feature_norm",
        "has_reaction",
        "has_pathway",
        "total_graph_coverage",
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df["tabular_abs_error"] = (df["y_true"] - df["tabular_pred"]).abs()
    df["raw_abs_error"] = (df["y_true"] - df["gated_fusion_raw_pred"]).abs()
    df["pareto_abs_error"] = (df["y_true"] - df["gated_fusion_pareto_pred"]).abs()

    df["raw_error_improvement"] = df["tabular_abs_error"] - df["raw_abs_error"]
    df["pareto_error_improvement"] = df["tabular_abs_error"] - df["pareto_abs_error"]

    out_csv = outputs / f"gated_fusion_predictions_{args.split}_seed{args.seed}_{args.missing_mode}.csv"
    df.to_csv(out_csv, index=False)

    out_meta = outputs / f"gated_fusion_predictions_{args.split}_seed{args.seed}_{args.missing_mode}_meta.json"
    with open(out_meta, "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "split": args.split,
                "missing_mode": args.missing_mode,
                "tabular_test_metrics": tab_test_metrics,
                "gated_fusion_raw_test_metrics": trained["raw_test"],
                "gated_fusion_pareto_alpha": pareto_alpha,
                "alpha_table": alpha_table,
                "num_rows": len(df),
            },
            f,
            indent=2,
        )

    print("\nSaved:")
    print(" -", out_csv)
    print(" -", out_meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))

    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])
    parser.add_argument("--pareto_epsilon", type=float, default=0.00025)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
