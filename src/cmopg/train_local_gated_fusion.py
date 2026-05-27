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
    remove_cell_line_gene_edges,
    remove_gene_graph_stats,
)
from .train_local_reaction_matched import (
    prepare_graph,
    build_local_gene_features_specific,
    make_local_input,
    tabular_predict,
    metrics,
    metric_score,
)


class GatedLocalFusionResidual(nn.Module):
    """
    Gated fusion between:
      1. reaction-local residual correction
      2. no-reaction-local residual correction

    final residual =
      scale * [ gate * reaction_residual + (1 - gate) * no_reaction_residual ]
    """

    def __init__(self, reaction_dim, no_reaction_dim, hidden_dim=128, dropout=0.10):
        super().__init__()

        self.reaction_head = nn.Sequential(
            nn.Linear(reaction_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.no_reaction_head = nn.Sequential(
            nn.Linear(no_reaction_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.gate_head = nn.Sequential(
            nn.Linear(reaction_dim + no_reaction_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Small initial residual scale for stability.
        self.residual_logit = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x_reaction, x_no_reaction):
        reaction_raw = self.reaction_head(x_reaction).squeeze(-1)
        no_reaction_raw = self.no_reaction_head(x_no_reaction).squeeze(-1)

        gate_input = torch.cat([x_reaction, x_no_reaction], dim=1)
        gate = torch.sigmoid(self.gate_head(gate_input)).squeeze(-1)

        scale = 0.50 * torch.sigmoid(self.residual_logit)

        fused_raw = gate * reaction_raw + (1.0 - gate) * no_reaction_raw
        residual = scale * fused_raw

        return residual, scale, gate


@torch.no_grad()
def evaluate_gated(model, x_reaction, x_no_reaction, base_pred, y):
    model.eval()

    residual, scale, gate = model(x_reaction, x_no_reaction)
    pred = base_pred.reshape(-1) + residual.reshape(-1)

    out = metrics(y.cpu().numpy(), pred.cpu().numpy())

    return out, float(scale.item()), float(gate.mean().item())


def train_gated_fusion(
    x_reaction_train,
    x_no_reaction_train,
    y_train,
    base_train,
    x_reaction_valid,
    x_no_reaction_valid,
    y_valid,
    base_valid,
    x_reaction_test,
    x_no_reaction_test,
    y_test,
    base_test,
    residual_epochs=30,
    select_metric="spearman",
    seed=42,
):
    set_seed(seed)

    model = GatedLocalFusionResidual(
        reaction_dim=x_reaction_train.size(1),
        no_reaction_dim=x_no_reaction_train.size(1),
        hidden_dim=128,
        dropout=0.10,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid = None
    best_scale = None
    best_gate_mean = None

    print("\nSTAGE 2: training GATED LOCAL FUSION residual")

    for epoch in range(1, residual_epochs + 1):
        model.train()

        opt.zero_grad()

        residual, scale, gate = model(x_reaction_train, x_no_reaction_train)
        pred = base_train.reshape(-1) + residual.reshape(-1)

        mse_loss = F.mse_loss(pred, y_train.reshape(-1))

        # Small regularization on residual scale.
        scale_reg = 0.001 * scale.pow(2)

        # Mild gate entropy regularization to avoid instant collapse.
        # This encourages the model to consider both branches early.
        gate_entropy = -(
            gate.clamp(1e-6, 1 - 1e-6) * torch.log(gate.clamp(1e-6, 1 - 1e-6))
            + (1 - gate).clamp(1e-6, 1 - 1e-6)
            * torch.log((1 - gate).clamp(1e-6, 1 - 1e-6))
        ).mean()

        entropy_reg = -0.0001 * gate_entropy

        loss = mse_loss + scale_reg + entropy_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        valid_metrics, scale_value, gate_mean = evaluate_gated(
            model,
            x_reaction_valid,
            x_no_reaction_valid,
            base_valid,
            y_valid,
        )

        score = metric_score(valid_metrics, select_metric)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_valid = valid_metrics
            best_scale = scale_value
            best_gate_mean = gate_mean
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"gated_epoch={epoch:03d} "
            f"loss={loss.item():.4f} "
            f"valid_rmse={valid_metrics['rmse']:.4f} "
            f"valid_pearson={valid_metrics['pearson']:.4f} "
            f"valid_spearman={valid_metrics['spearman']:.4f} "
            f"res_scale={scale_value:.6f} "
            f"gate_mean={gate_mean:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    valid_final, scale_final, gate_mean_final = evaluate_gated(
        model,
        x_reaction_valid,
        x_no_reaction_valid,
        base_valid,
        y_valid,
    )

    test_final, _, gate_mean_test = evaluate_gated(
        model,
        x_reaction_test,
        x_no_reaction_test,
        base_test,
        y_test,
    )

    return {
        "model": model,
        "selected_epoch": best_epoch,
        "selected_valid_metrics": best_valid,
        "selected_scale": best_scale,
        "selected_gate_mean": best_gate_mean,
        "valid_final": valid_final,
        "test_final": test_final,
        "scale_final": scale_final,
        "gate_mean_valid": gate_mean_final,
        "gate_mean_test": gate_mean_test,
    }


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    raw_data = torch.load(proc / "heterodata.pt", weights_only=False)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(proc, cfg, args.split)

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        args.missing_mode,
    )

    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Select metric: {args.select_metric}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    # ------------------------------------------------------------
    # Stage 1: train one shared tabular model.
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: TRAINING ONE SHARED TABULAR MLP")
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
    # Build filtered reaction-local features.
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("BUILDING FILTERED REACTION-LOCAL FEATURES")
    print("=" * 100)

    reaction_data = prepare_graph(
        raw_data,
        "local_bio_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    if args.missing_mode == "no_graph_stats":
        reaction_data = remove_gene_graph_stats(reaction_data)

    reaction_gene_x = build_local_gene_features_specific(reaction_data)

    x_reaction_train = make_local_input(
        train_batch[2], train_batch[1], reaction_gene_x, base_train
    )
    x_reaction_valid = make_local_input(
        valid_batch[2], valid_batch[1], reaction_gene_x, base_valid
    )
    x_reaction_test = make_local_input(
        test_batch[2], test_batch[1], reaction_gene_x, base_test
    )

    # ------------------------------------------------------------
    # Build filtered no-reaction-local features.
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("BUILDING FILTERED NO-REACTION-LOCAL FEATURES")
    print("=" * 100)

    no_reaction_data = prepare_graph(
        raw_data,
        "local_no_reaction_filtered",
        seed=args.seed,
        max_reaction_genes=args.max_reaction_genes,
        max_reaction_pathways=args.max_reaction_pathways,
        max_pathway_genes=args.max_pathway_genes,
        max_pathway_reactions=args.max_pathway_reactions,
    )

    if args.missing_mode == "no_graph_stats":
        no_reaction_data = remove_gene_graph_stats(no_reaction_data)

    no_reaction_gene_x = build_local_gene_features_specific(no_reaction_data)

    x_no_reaction_train = make_local_input(
        train_batch[2], train_batch[1], no_reaction_gene_x, base_train
    )
    x_no_reaction_valid = make_local_input(
        valid_batch[2], valid_batch[1], no_reaction_gene_x, base_valid
    )
    x_no_reaction_test = make_local_input(
        test_batch[2], test_batch[1], no_reaction_gene_x, base_test
    )

    print(f"Reaction local input dim: {x_reaction_train.size(1)}")
    print(f"No-reaction local input dim: {x_no_reaction_train.size(1)}")

    # ------------------------------------------------------------
    # Stage 2: train gated fusion.
    # ------------------------------------------------------------
    result = train_gated_fusion(
        x_reaction_train=x_reaction_train,
        x_no_reaction_train=x_no_reaction_train,
        y_train=train_batch[3],
        base_train=base_train,
        x_reaction_valid=x_reaction_valid,
        x_no_reaction_valid=x_no_reaction_valid,
        y_valid=valid_batch[3],
        base_valid=base_valid,
        x_reaction_test=x_reaction_test,
        x_no_reaction_test=x_no_reaction_test,
        y_test=test_batch[3],
        base_test=base_test,
        residual_epochs=args.residual_epochs,
        select_metric=args.select_metric,
        seed=args.seed,
    )

    final_results = {
        "split": args.split,
        "seed": args.seed,
        "mode": "local_gated_fusion_filtered",
        "missing_mode": args.missing_mode,
        "select_metric": args.select_metric,
        "matched_tabular": True,
        "filtered": True,
        "gated_fusion": True,
        "hub_thresholds": {
            "max_reaction_genes": args.max_reaction_genes,
            "max_reaction_pathways": args.max_reaction_pathways,
            "max_pathway_genes": args.max_pathway_genes,
            "max_pathway_reactions": args.max_pathway_reactions,
        },
        "selected_epoch": result["selected_epoch"],
        "selected_valid_metrics": result["selected_valid_metrics"],
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "local_gated_fusion": {
            "valid": result["valid_final"],
            "test": result["test_final"],
        },
        "residual_scale": result["scale_final"],
        "gate_mean_valid": result["gate_mean_valid"],
        "gate_mean_test": result["gate_mean_test"],
        "reaction_input_dim": int(x_reaction_train.size(1)),
        "no_reaction_input_dim": int(x_no_reaction_train.size(1)),
    }

    out_path = outputs / (
        f"local_gated_fusion_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.json"
    )

    with open(out_path, "w") as f:
        json.dump(final_results, f, indent=2)

    torch.save(
        result["model"].state_dict(),
        outputs / f"local_gated_fusion_model_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.pt",
    )

    print("\nFINAL GATED-FUSION RESULTS")
    print(json.dumps(final_results, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])
    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
