import argparse
import json
from pathlib import Path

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
    metrics,
)


def score_metric(m, metric):
    if metric == "spearman":
        return m["spearman"]
    if metric == "pearson":
        return m["pearson"]
    if metric == "rmse":
        return -m["rmse"]
    raise ValueError(f"Unknown metric: {metric}")


class GatedFusionResidual(nn.Module):
    """
    Gated fusion model.

    It learns two residual branches:
      - reaction-specific branch from local_bio_filtered features
      - no-reaction branch from local_no_reaction_filtered features

    Then it learns a per-sample gate:

      residual = gate * reaction_residual + (1 - gate) * no_reaction_residual

    Final prediction:

      y_hat = tabular_prediction + scale * residual
    """

    def __init__(self, bio_dim, nr_dim, hidden_dim=128, gate_hidden=64, dropout=0.10):
        super().__init__()

        self.bio_branch = nn.Sequential(
            nn.Linear(bio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.nr_branch = nn.Sequential(
            nn.Linear(nr_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.gate_net = nn.Sequential(
            nn.Linear(bio_dim + nr_dim + 1, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 1),
        )

        # Keep residual conservative at the beginning.
        self.residual_logit = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x_bio, x_nr, base_pred):
        base_col = base_pred.reshape(-1, 1).float()

        bio_r = self.bio_branch(x_bio.float()).squeeze(-1)
        nr_r = self.nr_branch(x_nr.float()).squeeze(-1)

        gate_input = torch.cat([x_bio.float(), x_nr.float(), base_col], dim=1)
        gate = torch.sigmoid(self.gate_net(gate_input)).squeeze(-1)

        scale = 0.50 * torch.sigmoid(self.residual_logit)

        fused_residual = gate * bio_r + (1.0 - gate) * nr_r
        pred = base_pred.reshape(-1) + scale * fused_residual.reshape(-1)

        return pred, fused_residual, gate, scale


@torch.no_grad()
def eval_gated(model, x_bio, x_nr, base_pred, y, alpha=1.0):
    model.eval()

    pred_raw, residual, gate, scale = model(x_bio, x_nr, base_pred)

    # Convert to alpha-scaled residual around tabular base.
    pred = base_pred.reshape(-1) + float(alpha) * (pred_raw.reshape(-1) - base_pred.reshape(-1))

    m = metrics(
        y.detach().cpu().numpy(),
        pred.detach().cpu().numpy(),
    )

    return m, {
        "mean_gate": float(gate.detach().cpu().mean().item()),
        "std_gate": float(gate.detach().cpu().std().item()),
        "mean_scale": float(scale.detach().cpu().item()),
    }


def select_pareto_alpha(
    model,
    x_bio_valid,
    x_nr_valid,
    base_valid,
    y_valid,
    epsilon=0.00025,
):
    """
    Validation-only Pareto alpha.

    Rule:
      among alphas where validation RMSE <= tabular validation RMSE + epsilon,
      choose best validation Spearman,
      then Pearson,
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

    tab_metrics, _ = eval_gated(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        y_valid,
        alpha=0.0,
    )

    tab_rmse = tab_metrics["rmse"]
    rmse_limit = tab_rmse + float(epsilon)

    rows = []

    for alpha in alpha_grid:
        m, gate_info = eval_gated(
            model,
            x_bio_valid,
            x_nr_valid,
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
            "mean_gate": gate_info["mean_gate"],
            "std_gate": gate_info["std_gate"],
            "mean_scale": gate_info["mean_scale"],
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

    print("\nPARETO ALPHA SELECTION FOR GATED FUSION")
    print("-" * 120)
    print(f"Validation tabular RMSE: {tab_rmse:.6f}")
    print(f"Validation RMSE limit:   {rmse_limit:.6f}")
    print(f"Epsilon:                 {epsilon}")
    print(f"{'alpha':<8} {'rmse':<10} {'ok':<6} {'pearson':<10} {'spearman':<10} {'gate':<10}")
    print("-" * 120)

    for r in rows:
        ok = "yes" if r["rmse_ok"] else "no"
        mark = "<-- selected" if r["alpha"] == best["alpha"] else ""

        print(
            f"{r['alpha']:<8.2f} "
            f"{r['rmse']:<10.6f} "
            f"{ok:<6} "
            f"{r['pearson']:<10.6f} "
            f"{r['spearman']:<10.6f} "
            f"{r['mean_gate']:<10.4f} "
            f"{mark}"
        )

    return best["alpha"], rows


def train_gated_fusion(
    x_bio_train,
    x_nr_train,
    y_train,
    base_train,
    x_bio_valid,
    x_nr_valid,
    y_valid,
    base_valid,
    x_bio_test,
    x_nr_test,
    y_test,
    base_test,
    residual_epochs=30,
    select_metric="spearman",
    seed=42,
):
    set_seed(seed)

    model = GatedFusionResidual(
        bio_dim=x_bio_train.size(1),
        nr_dim=x_nr_train.size(1),
        hidden_dim=128,
        gate_hidden=64,
        dropout=0.10,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid = None
    best_gate = None

    print("\nSTAGE 2: training local_gated_fusion_filtered")
    print(f"Bio input dim:        {x_bio_train.size(1)}")
    print(f"No-reaction input dim:{x_nr_train.size(1)}")
    print(f"Selection metric:     {select_metric}")

    for epoch in range(1, residual_epochs + 1):
        model.train()
        opt.zero_grad()

        pred, residual, gate, scale = model(
            x_bio_train,
            x_nr_train,
            base_train,
        )

        loss = F.mse_loss(pred.reshape(-1), y_train.reshape(-1))

        # Conservative regularization.
        loss = loss + 0.001 * scale.pow(2)

        # Very mild gate entropy regularization to avoid collapse too early.
        # This is small enough not to dominate.
        gate_entropy = -(
            gate * torch.log(gate.clamp_min(1e-8))
            + (1 - gate) * torch.log((1 - gate).clamp_min(1e-8))
        ).mean()
        loss = loss - 0.0001 * gate_entropy

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        valid_metrics, gate_info = eval_gated(
            model,
            x_bio_valid,
            x_nr_valid,
            base_valid,
            y_valid,
            alpha=1.0,
        )

        score = score_metric(valid_metrics, select_metric)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_valid = valid_metrics
            best_gate = gate_info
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
            f"gate={gate_info['mean_gate']:.4f}±{gate_info['std_gate']:.4f} "
            f"scale={gate_info['mean_scale']:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    raw_valid, raw_valid_gate = eval_gated(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        y_valid,
        alpha=1.0,
    )

    raw_test, raw_test_gate = eval_gated(
        model,
        x_bio_test,
        x_nr_test,
        base_test,
        y_test,
        alpha=1.0,
    )

    return {
        "model": model,
        "selected_epoch": best_epoch,
        "selected_valid_metrics": best_valid,
        "selected_gate_info": best_gate,
        "raw_valid": raw_valid,
        "raw_test": raw_test,
        "raw_valid_gate": raw_valid_gate,
        "raw_test_gate": raw_test_gate,
    }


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
    print("LOCAL GATED FUSION FILTERED — TRUE MULTI-SPLIT TEST")
    print("=" * 100)
    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Select metric: {args.select_metric}")
    print(f"Pareto epsilon: {args.pareto_epsilon}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")

    # ------------------------------------------------------------
    # Stage 1: shared matched tabular model
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: training matched tabular baseline")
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

    base_train = tabular_predict(base_model, base_data, train_batch)
    base_valid = tabular_predict(base_model, base_data, valid_batch)
    base_test = tabular_predict(base_model, base_data, test_batch)

    tab_valid = metrics(valid_batch[3].cpu().numpy(), base_valid.cpu().numpy())
    tab_test = metrics(test_batch[3].cpu().numpy(), base_test.cpu().numpy())

    print("\nTABULAR PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    # ------------------------------------------------------------
    # Stage 2: build bio and no-reaction inputs
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: building local biological inputs")
    print("=" * 100)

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

    # ------------------------------------------------------------
    # Stage 3: train gated fusion
    # ------------------------------------------------------------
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

    pareto_valid, pareto_valid_gate = eval_gated(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        valid_batch[3],
        alpha=pareto_alpha,
    )

    pareto_test, pareto_test_gate = eval_gated(
        model,
        x_bio_test,
        x_nr_test,
        base_test,
        test_batch[3],
        alpha=pareto_alpha,
    )

    result = {
        "split": args.split,
        "seed": args.seed,
        "mode": "local_gated_fusion_filtered",
        "missing_mode": args.missing_mode,
        "matched_tabular": True,
        "uses_reaction_specific_branch": True,
        "uses_no_reaction_branch": True,
        "hub_filtered": True,
        "cell_specific_context": False,
        "select_metric": args.select_metric,
        "pareto_epsilon": args.pareto_epsilon,
        "selected_epoch": trained["selected_epoch"],
        "selected_valid_metrics": trained["selected_valid_metrics"],
        "selected_gate_info": trained["selected_gate_info"],
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "gated_fusion_raw": {
            "valid": trained["raw_valid"],
            "test": trained["raw_test"],
            "valid_gate": trained["raw_valid_gate"],
            "test_gate": trained["raw_test_gate"],
        },
        "gated_fusion_pareto": {
            "selected_alpha": pareto_alpha,
            "valid": pareto_valid,
            "test": pareto_test,
            "valid_gate": pareto_valid_gate,
            "test_gate": pareto_test_gate,
            "alpha_table": alpha_table,
        },
        "input_dims": {
            "bio_dim": int(x_bio_train.size(1)),
            "no_reaction_dim": int(x_nr_train.size(1)),
        },
        "hub_thresholds": {
            "max_reaction_genes": args.max_reaction_genes,
            "max_reaction_pathways": args.max_reaction_pathways,
            "max_pathway_genes": args.max_pathway_genes,
            "max_pathway_reactions": args.max_pathway_reactions,
        },
    }

    out_path = outputs / (
        f"gated_fusion_filtered_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{str(args.pareto_epsilon).replace('.', 'p')}.json"
    )

    model_path = outputs / (
        f"gated_fusion_filtered_model_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{str(args.pareto_epsilon).replace('.', 'p')}.pt"
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    torch.save(model.state_dict(), model_path)

    print("\nFINAL GATED FUSION RESULT")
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
