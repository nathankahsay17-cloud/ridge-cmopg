import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
)


def np_spearman(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)

    ar = np.argsort(np.argsort(a)).astype(float)
    br = np.argsort(np.argsort(b)).astype(float)

    if ar.std() == 0 or br.std() == 0:
        return 0.0

    return float(np.corrcoef(ar, br)[0, 1])


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    if y_true.std() == 0 or y_pred.std() == 0:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])

    spearman = np_spearman(y_true, y_pred)

    return {
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
        "spearman": spearman,
    }


class RSFResidualCorrector(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.10):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.residual_logit = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x):
        residual = self.net(x).squeeze(-1)
        scale = 0.50 * torch.sigmoid(self.residual_logit)
        return scale * residual, scale


@torch.no_grad()
def eval_model(model, x, base_pred, y, alpha=1.0):
    model.eval()
    residual, scale = model(x)
    pred = base_pred.reshape(-1) + float(alpha) * residual.reshape(-1)

    out = metrics(
        y.cpu().numpy(),
        pred.detach().cpu().numpy(),
    )

    return out, float(scale.item()), pred.detach().cpu().numpy().reshape(-1)


def train_raw_rsf(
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
    seed=42,
):
    """
    Final raw C-MOPG-RSF:
      - reaction-specific local_bio_filtered features
      - epoch selected by validation Spearman
      - no alpha shrinkage
    """
    set_seed(seed)

    model = RSFResidualCorrector(
        input_dim=x_train.size(1),
        hidden_dim=128,
        dropout=0.10,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    best_score = -float("inf")
    best_epoch = None
    best_state = None
    best_valid = None

    print("\nSTAGE 2: training raw C-MOPG-RSF residual")
    print(f"Residual input dim: {x_train.size(1)}")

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

        valid_metrics, scale_value, _ = eval_model(
            model,
            x_valid,
            base_valid,
            y_valid,
            alpha=1.0,
        )

        score = valid_metrics["spearman"]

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

    raw_valid, scale_value, raw_valid_pred = eval_model(
        model,
        x_valid,
        base_valid,
        y_valid,
        alpha=1.0,
    )

    raw_test, _, raw_test_pred = eval_model(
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
        "raw_valid_pred": raw_valid_pred,
        "raw_test_pred": raw_test_pred,
        "residual_scale": scale_value,
    }


def select_pareto_alpha(
    model,
    x_valid,
    base_valid,
    y_valid,
    epsilon=0.00025,
):
    """
    C-MOPG-RSF-Pareto:
      choose alpha on validation only.

    Rule:
      among alphas with validation RMSE <= tabular validation RMSE + epsilon,
      choose best Spearman, then best Pearson, then lowest RMSE.
    """
    alpha_grid = [
        0.00,
        0.01, 0.02, 0.03, 0.04, 0.05,
        0.08, 0.10, 0.12, 0.15, 0.18,
        0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.60, 0.70, 0.80,
        0.90, 1.00,
    ]

    tab_metrics, _, _ = eval_model(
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
        m, _, _ = eval_model(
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

    print("\nPARETO ALPHA SELECTION")
    print("-" * 110)
    print(f"Validation tabular RMSE: {tab_rmse:.6f}")
    print(f"Validation RMSE limit:   {rmse_limit:.6f}")
    print(f"Epsilon:                 {epsilon}")
    print(f"{'alpha':<8} {'rmse':<10} {'ok':<6} {'pearson':<10} {'spearman':<10}")
    print("-" * 110)

    for r in rows:
        ok = "yes" if r["rmse_ok"] else "no"
        mark = "<-- selected" if r["alpha"] == best_alpha else ""

        print(
            f"{r['alpha']:<8.2f} "
            f"{r['rmse']:<10.6f} "
            f"{ok:<6} "
            f"{r['pearson']:<10.6f} "
            f"{r['spearman']:<10.6f} "
            f"{mark}"
        )

    return best_alpha, rows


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
    print("FINAL C-MOPG-RSF TRAINER")
    print("=" * 100)
    print(f"Variant: {args.variant}")
    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")

    # ------------------------------------------------------------------
    # Stage 1: matched tabular baseline
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: training matched tabular baseline")
    print("=" * 100)

    graph_data = prepare_graph(
        raw_data,
        "local_bio_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    if args.missing_mode == "no_graph_stats":
        graph_data = remove_gene_graph_stats(graph_data)

    base_model = ResidualCMOPG(
        metadata=graph_data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    # Initialize lazy modules.
    base_model.eval()
    with torch.no_grad():
        _ = base_model(
            graph_data,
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

    base_train = tabular_predict(base_model, graph_data, train_batch)
    base_valid = tabular_predict(base_model, graph_data, valid_batch)
    base_test = tabular_predict(base_model, graph_data, test_batch)

    tab_valid = metrics(
        valid_batch[3].cpu().numpy(),
        base_valid.cpu().numpy(),
    )

    tab_test = metrics(
        test_batch[3].cpu().numpy(),
        base_test.cpu().numpy(),
    )

    print("\nTABULAR PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    # ------------------------------------------------------------------
    # Stage 2: reaction-specific local features
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: building reaction-specific local features")
    print("=" * 100)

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

    trained = train_raw_rsf(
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
        seed=args.seed,
    )

    model = trained["model"]

    if args.variant == "raw":
        selected_alpha = 1.0
        alpha_table = []

    elif args.variant == "pareto":
        selected_alpha, alpha_table = select_pareto_alpha(
            model,
            x_valid,
            base_valid,
            valid_batch[3],
            epsilon=args.pareto_epsilon,
        )

    else:
        raise ValueError(f"Unknown variant: {args.variant}")

    final_valid, _, _ = eval_model(
        model,
        x_valid,
        base_valid,
        valid_batch[3],
        alpha=selected_alpha,
    )

    final_test, _, _ = eval_model(
        model,
        x_test,
        base_test,
        test_batch[3],
        alpha=selected_alpha,
    )

    result = {
        "split": args.split,
        "seed": args.seed,
        "variant": args.variant,
        "model_name": "C-MOPG-RSF" if args.variant == "raw" else "C-MOPG-RSF-Pareto",
        "mode": "local_bio_filtered",
        "missing_mode": args.missing_mode,
        "matched_tabular": True,
        "reaction_specific_features": True,
        "hub_filtered": True,
        "cell_specific_context": False,
        "gated_fusion": False,
        "stacked_ensemble": False,
        "selected_epoch": trained["selected_epoch"],
        "selected_alpha": selected_alpha,
        "pareto_epsilon": args.pareto_epsilon if args.variant == "pareto" else None,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "raw_c_mopg_rsf": {
            "valid": trained["raw_valid"],
            "test": trained["raw_test"],
        },
        "final_model": {
            "valid": final_valid,
            "test": final_test,
        },
        "alpha_table": alpha_table,
        "residual_scale": trained["residual_scale"],
        "input_dim": int(x_train.size(1)),
        "hub_thresholds": {
            "max_reaction_genes": args.max_reaction_genes,
            "max_reaction_pathways": args.max_reaction_pathways,
            "max_pathway_genes": args.max_pathway_genes,
            "max_pathway_reactions": args.max_pathway_reactions,
        },
    }

    out_path = outputs / (
        f"final_rsf_{args.variant}_{args.split}_seed{args.seed}_{args.missing_mode}.json"
    )

    model_path = outputs / (
        f"final_rsf_{args.variant}_model_{args.split}_seed{args.seed}_{args.missing_mode}.pt"
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    torch.save(model.state_dict(), model_path)

    print("\nFINAL RESULT")
    print(json.dumps(result, indent=2))
    print(f"\nSaved result: {out_path}")
    print(f"Saved model:  {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument(
        "--split",
        default="zero_shot_gene",
        choices=["random", "zero_shot_gene", "zero_shot_cell"],
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--variant", choices=["raw", "pareto"], default="raw")
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))

    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)

    parser.add_argument("--pareto_epsilon", type=float, default=0.00025)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
