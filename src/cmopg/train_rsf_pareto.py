import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
    LocalResidualCorrector,
)


def score_metric(m, metric):
    if metric == "spearman":
        return m["spearman"]
    if metric == "pearson":
        return m["pearson"]
    if metric == "rmse":
        return -m["rmse"]
    raise ValueError(f"Unknown metric: {metric}")


@torch.no_grad()
def eval_residual(model, x, base_pred, y, alpha=1.0):
    model.eval()
    residual, scale = model(x)
    pred = base_pred.reshape(-1) + float(alpha) * residual.reshape(-1)
    out = metrics(y.cpu().numpy(), pred.cpu().numpy())
    return out, float(scale.item())


def train_raw_residual(
    x_train,
    y_train,
    base_train,
    x_valid,
    y_valid,
    base_valid,
    x_test,
    y_test,
    base_test,
    residual_epochs=30,
    select_metric="spearman",
    seed=42,
):
    """
    Train the raw reaction-specific local residual model.

    This keeps the strongest previous behavior:
      - epoch selected by validation Spearman by default
      - no cell-specific expression weighting
      - no hard alpha shrinkage during training

    Pareto alpha is applied after training using validation only.
    """
    set_seed(seed)

    model = LocalResidualCorrector(
        input_dim=x_train.size(1),
        hidden_dim=128,
        dropout=0.10,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid = None

    print("\nSTAGE 2: training RAW reaction-specific local residual")
    print(f"Residual input dim: {x_train.size(1)}")
    print(f"Epoch selection metric: {select_metric}")

    for epoch in range(1, residual_epochs + 1):
        model.train()
        opt.zero_grad()

        residual, scale = model(x_train)
        pred = base_train.reshape(-1) + residual.reshape(-1)

        loss = F.mse_loss(pred, y_train.reshape(-1))
        loss = loss + 0.001 * scale.pow(2)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        valid_metrics, scale_value = eval_residual(
            model,
            x_valid,
            base_valid,
            y_valid,
            alpha=1.0,
        )

        score = score_metric(valid_metrics, select_metric)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_valid = valid_metrics
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"epoch={epoch:03d} "
            f"loss={loss.item():.5f} "
            f"valid_rmse={valid_metrics['rmse']:.6f} "
            f"valid_pearson={valid_metrics['pearson']:.6f} "
            f"valid_spearman={valid_metrics['spearman']:.6f} "
            f"scale={scale_value:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    raw_valid, raw_scale = eval_residual(
        model,
        x_valid,
        base_valid,
        y_valid,
        alpha=1.0,
    )

    raw_test, _ = eval_residual(
        model,
        x_test,
        base_test,
        y_test,
        alpha=1.0,
    )

    return {
        "model": model,
        "selected_epoch": best_epoch,
        "selected_valid_metrics": best_valid,
        "raw_valid": raw_valid,
        "raw_test": raw_test,
        "raw_scale": raw_scale,
    }


def select_pareto_alpha(
    model,
    x_valid,
    base_valid,
    y_valid,
    epsilon=0.00025,
):
    """
    Pareto alpha rule.

    Goal:
      Keep as much Spearman/Pearson as possible, while allowing only a tiny
      RMSE degradation relative to tabular validation RMSE.

    Rule:
      among alphas where RMSE <= tabular_RMSE + epsilon,
      choose best validation Spearman,
      then best Pearson,
      then lowest RMSE,
      then larger alpha.
    """
    alpha_grid = [
        0.00,
        0.01, 0.02, 0.03, 0.04, 0.05,
        0.08, 0.10, 0.12, 0.15, 0.18,
        0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.60, 0.70, 0.80,
        0.90, 1.00,
    ]

    tab_metrics, _ = eval_residual(
        model,
        x_valid,
        base_valid,
        y_valid,
        alpha=0.0,
    )

    tab_rmse = tab_metrics["rmse"]
    rmse_limit = tab_rmse + float(epsilon)

    rows = []

    for alpha in alpha_grid:
        m, _ = eval_residual(
            model,
            x_valid,
            base_valid,
            y_valid,
            alpha=alpha,
        )

        rmse_ok = m["rmse"] <= rmse_limit

        rows.append({
            "alpha": alpha,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "pearson": m["pearson"],
            "spearman": m["spearman"],
            "rmse_ok": bool(rmse_ok),
            "tab_rmse": tab_rmse,
            "rmse_limit": rmse_limit,
        })

    feasible = [r for r in rows if r["rmse_ok"]]

    if not feasible:
        feasible = [rows[0]]

    best = max(
        feasible,
        key=lambda r: (
            r["spearman"],
            r["pearson"],
            -r["rmse"],
            r["alpha"],
        ),
    )

    best_alpha = best["alpha"]

    best_metrics = {
        "rmse": best["rmse"],
        "mae": best["mae"],
        "pearson": best["pearson"],
        "spearman": best["spearman"],
    }

    print("\nPARETO ALPHA SELECTION ON VALIDATION")
    print("-" * 120)
    print(f"Tabular valid RMSE: {tab_rmse:.6f}")
    print(f"RMSE limit:         {rmse_limit:.6f}")
    print(f"Epsilon:            {epsilon}")
    print(f"{'alpha':<8} {'rmse':<10} {'ok':<6} {'pearson':<10} {'spearman':<10}")
    print("-" * 120)

    for r in rows:
        mark = "<-- selected" if r["alpha"] == best_alpha else ""
        ok = "yes" if r["rmse_ok"] else "no"

        print(
            f"{r['alpha']:<8.2f} "
            f"{r['rmse']:<10.6f} "
            f"{ok:<6} "
            f"{r['pearson']:<10.6f} "
            f"{r['spearman']:<10.6f} "
            f"{mark}"
        )

    return best_alpha, best_metrics, rows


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

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print("=" * 100)
    print("C-MOPG-RSF-PARETO")
    print("=" * 100)
    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Modes: {modes}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Epoch select metric: {args.select_metric}")
    print(f"Pareto epsilon: {args.pareto_epsilon}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    # ------------------------------------------------------------
    # Stage 1: shared matched tabular predictor
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: TRAINING SHARED TABULAR MLP")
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

    # Initialize lazy modules.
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

    tab_valid = metrics(valid_batch[3].cpu().numpy(), base_valid.cpu().numpy())
    tab_test = metrics(test_batch[3].cpu().numpy(), base_test.cpu().numpy())

    print("\nSHARED TABULAR PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    # ------------------------------------------------------------
    # Stage 2: per-mode raw residual + Pareto alpha
    # ------------------------------------------------------------
    all_results = {}

    for mode in modes:
        print("\n" + "=" * 100)
        print(f"MODE: {mode}")
        print("=" * 100)

        graph_data = prepare_graph(
            raw_data,
            mode,
            seed=args.seed,
            max_reaction_genes=args.max_reaction_genes,
            max_reaction_pathways=args.max_reaction_pathways,
            max_pathway_genes=args.max_pathway_genes,
            max_pathway_reactions=args.max_pathway_reactions,
        )

        if args.missing_mode == "no_graph_stats":
            graph_data = remove_gene_graph_stats(graph_data)

        # IMPORTANT:
        # This intentionally uses reaction-specific local features,
        # but NOT the cell-line-specific reaction context that performed worse.
        local_gene_x = build_local_gene_features_specific(graph_data)

        x_train = make_local_input(
            train_batch[2],
            train_batch[1],
            local_gene_x,
            base_train,
        )

        x_valid = make_local_input(
            valid_batch[2],
            valid_batch[1],
            local_gene_x,
            base_valid,
        )

        x_test = make_local_input(
            test_batch[2],
            test_batch[1],
            local_gene_x,
            base_test,
        )

        trained = train_raw_residual(
            x_train=x_train,
            y_train=train_batch[3],
            base_train=base_train,
            x_valid=x_valid,
            y_valid=valid_batch[3],
            base_valid=base_valid,
            x_test=x_test,
            y_test=test_batch[3],
            base_test=base_test,
            residual_epochs=args.residual_epochs,
            select_metric=args.select_metric,
            seed=args.seed,
        )

        model = trained["model"]

        pareto_alpha, pareto_valid, pareto_table = select_pareto_alpha(
            model,
            x_valid,
            base_valid,
            valid_batch[3],
            epsilon=args.pareto_epsilon,
        )

        pareto_test, _ = eval_residual(
            model,
            x_test,
            base_test,
            test_batch[3],
            alpha=pareto_alpha,
        )

        results = {
            "split": args.split,
            "seed": args.seed,
            "mode": mode,
            "missing_mode": args.missing_mode,
            "matched_tabular": True,
            "reaction_specific_features": True,
            "hub_filtered": "filtered" in mode,
            "cell_specific_context": False,
            "pareto_alpha": True,
            "pareto_epsilon": args.pareto_epsilon,
            "select_metric": args.select_metric,
            "selected_epoch": trained["selected_epoch"],
            "selected_valid_metrics": trained["selected_valid_metrics"],
            "tabular_inside_model": {
                "valid": tab_valid,
                "test": tab_test,
            },
            "raw_local_residual_cmopg": {
                "valid": trained["raw_valid"],
                "test": trained["raw_test"],
            },
            "pareto_local_residual_cmopg": {
                "valid": pareto_valid,
                "test": pareto_test,
            },
            "pareto_alpha_selection": {
                "selected_alpha": pareto_alpha,
                "alpha_table": pareto_table,
            },
            "residual_scale": trained["raw_scale"],
            "input_dim": int(x_train.size(1)),
            "hub_thresholds": {
                "max_reaction_genes": args.max_reaction_genes,
                "max_reaction_pathways": args.max_reaction_pathways,
                "max_pathway_genes": args.max_pathway_genes,
                "max_pathway_reactions": args.max_pathway_reactions,
            },
        }

        eps_tag = str(args.pareto_epsilon).replace(".", "p")
        out_path = outputs / (
            f"rsf_pareto_{args.split}_seed{args.seed}_{mode}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}.json"
        )

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

        torch.save(
            model.state_dict(),
            outputs / (
                f"rsf_pareto_model_{args.split}_seed{args.seed}_{mode}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}.pt"
            ),
        )

        all_results[mode] = results

        print("\nFINAL MODE RESULT")
        print(json.dumps(results, indent=2))
        print(f"Saved: {out_path}")

    summary_path = outputs / (
        f"rsf_pareto_summary_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.json"
    )

    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved seed summary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument(
        "--split",
        default="zero_shot_gene",
        choices=["random", "zero_shot_gene", "zero_shot_cell"],
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--modes",
        default="local_bio_filtered,local_no_reaction_filtered,local_shuffled_filtered,local_degree_shuffled_filtered",
    )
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
