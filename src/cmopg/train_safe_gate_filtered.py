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
from .train_gated_fusion_filtered import (
    train_gated_fusion,
    select_pareto_alpha,
)


def score_metric(m, metric):
    if metric == "spearman":
        return m["spearman"]
    if metric == "pearson":
        return m["pearson"]
    if metric == "rmse":
        return -m["rmse"]
    raise ValueError(f"Unknown metric: {metric}")


class SafeGateMLP(nn.Module):
    """
    Learns s in:

        y_safe = y_tabular + s * (y_expert - y_tabular)

    s is constrained to [0, 1].

    Initial bias is conservative, so it starts close to tabular.
    """

    def __init__(self, input_dim, hidden_dim=32, dropout=0.05, init_bias=-1.5):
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

        # Conservative initialization: sigmoid(-1.5) ≈ 0.18
        with torch.no_grad():
            last = self.net[-1]
            if isinstance(last, nn.Linear):
                last.bias.fill_(float(init_bias))

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


@torch.no_grad()
def gated_expert_features(model, x_bio, x_nr, base_pred, alpha=1.0):
    """
    Returns:
      expert prediction
      feature matrix for SafeGate
      per-sample diagnostics

    Feature columns:
      0  tabular prediction
      1  expert prediction
      2  expert - tabular
      3  abs(expert - tabular)
      4  gated-fusion reaction/no-reaction mix gate
      5  abs(mix_gate - 0.5)
      6  residual scale
      7  reaction branch raw residual
      8  no-reaction branch raw residual
      9  abs(reaction branch - no-reaction branch)
    """
    model.eval()

    base = base_pred.reshape(-1).float()

    # Match the GatedFusionResidual forward pass.
    bio_r = model.bio_branch(x_bio.float()).squeeze(-1)
    nr_r = model.nr_branch(x_nr.float()).squeeze(-1)

    gate_input = torch.cat(
        [x_bio.float(), x_nr.float(), base.reshape(-1, 1)],
        dim=1,
    )

    mix_gate = torch.sigmoid(model.gate_net(gate_input)).squeeze(-1)
    scale = 0.50 * torch.sigmoid(model.residual_logit)

    fused_residual = mix_gate * bio_r + (1.0 - mix_gate) * nr_r
    expert_raw = base + scale * fused_residual

    expert = base + float(alpha) * (expert_raw - base)
    diff = expert - base

    scale_col = torch.ones_like(base) * scale

    feats = torch.stack(
        [
            base,
            expert,
            diff,
            diff.abs(),
            mix_gate,
            (mix_gate - 0.5).abs(),
            scale_col,
            bio_r,
            nr_r,
            (bio_r - nr_r).abs(),
        ],
        dim=1,
    )

    info = {
        "mean_expert_delta": float(diff.mean().item()),
        "mean_abs_expert_delta": float(diff.abs().mean().item()),
        "mean_mix_gate": float(mix_gate.mean().item()),
        "std_mix_gate": float(mix_gate.std().item()),
        "mean_scale": float(scale.item()),
        "mean_branch_disagreement": float((bio_r - nr_r).abs().mean().item()),
    }

    return expert.detach(), feats.detach(), info


@torch.no_grad()
def eval_safe_gate(
    safe_model,
    feats,
    base_pred,
    expert_pred,
    y,
    feat_mean,
    feat_std,
):
    safe_model.eval()

    x = (feats - feat_mean) / feat_std
    s = safe_model(x)

    base = base_pred.reshape(-1).float()
    expert = expert_pred.reshape(-1).float()

    pred = base + s * (expert - base)

    m = metrics(
        y.detach().cpu().numpy(),
        pred.detach().cpu().numpy(),
    )

    info = {
        "mean_safety_gate": float(s.detach().cpu().mean().item()),
        "std_safety_gate": float(s.detach().cpu().std().item()),
        "mean_abs_safe_delta": float((pred - base).detach().cpu().abs().mean().item()),
    }

    return m, info


def train_safe_gate(
    feats_valid,
    base_valid,
    expert_valid,
    y_valid,
    feats_test,
    base_test,
    expert_test,
    y_test,
    seed=42,
    select_metric="spearman",
    epochs=150,
    batch_size=8192,
    lr=1e-3,
    weight_decay=1e-4,
    trust_l1=0.0005,
    meta_valid_fraction=0.25,
):
    """
    Train SafeGate using validation data only.

    It internally splits the validation data into:
      - meta_train: trains the SafeGate
      - meta_valid: selects the best epoch

    Test labels are never used for fitting or selecting the SafeGate.
    """
    set_seed(seed)

    n = feats_valid.size(0)
    gen = torch.Generator().manual_seed(seed + 999)

    perm = torch.randperm(n, generator=gen)
    n_meta_valid = max(1000, int(round(n * float(meta_valid_fraction))))
    n_meta_valid = min(n_meta_valid, n // 2)

    meta_valid_idx = perm[:n_meta_valid]
    meta_train_idx = perm[n_meta_valid:]

    f_train = feats_valid[meta_train_idx].float()
    f_meta = feats_valid[meta_valid_idx].float()

    feat_mean = f_train.mean(dim=0, keepdim=True)
    feat_std = f_train.std(dim=0, keepdim=True).clamp_min(1e-6)

    x_train = (f_train - feat_mean) / feat_std
    x_meta = (f_meta - feat_mean) / feat_std

    base_train = base_valid.reshape(-1).float()[meta_train_idx]
    expert_train = expert_valid.reshape(-1).float()[meta_train_idx]
    y_train = y_valid.reshape(-1).float()[meta_train_idx]

    base_meta = base_valid.reshape(-1).float()[meta_valid_idx]
    expert_meta = expert_valid.reshape(-1).float()[meta_valid_idx]
    y_meta = y_valid.reshape(-1).float()[meta_valid_idx]

    model = SafeGateMLP(
        input_dim=feats_valid.size(1),
        hidden_dim=32,
        dropout=0.05,
        init_bias=-1.5,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_meta_metrics = None
    best_meta_info = None

    print("\nTRAINING SAFEGATE")
    print("-" * 100)
    print(f"Validation examples:     {n:,}")
    print(f"Meta-train examples:     {len(meta_train_idx):,}")
    print(f"Meta-valid examples:     {len(meta_valid_idx):,}")
    print(f"SafeGate input dim:      {feats_valid.size(1)}")
    print(f"Epochs:                  {epochs}")
    print(f"Batch size:              {batch_size}")
    print(f"Trust L1:                {trust_l1}")
    print(f"Selection metric:        {select_metric}")

    for epoch in range(1, int(epochs) + 1):
        model.train()

        idx = torch.randperm(x_train.size(0), generator=gen)
        epoch_loss = 0.0
        n_seen = 0

        for start in range(0, x_train.size(0), int(batch_size)):
            bidx = idx[start:start + int(batch_size)]

            xb = x_train[bidx]
            base_b = base_train[bidx]
            expert_b = expert_train[bidx]
            yb = y_train[bidx]

            opt.zero_grad()

            s = model(xb)
            pred = base_b + s * (expert_b - base_b)

            mse = F.mse_loss(pred.reshape(-1), yb.reshape(-1))
            gate_penalty = float(trust_l1) * s.mean()

            loss = mse + gate_penalty

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            epoch_loss += float(loss.item()) * len(bidx)
            n_seen += len(bidx)

        # Evaluate on meta-valid.
        with torch.no_grad():
            s_meta = model(x_meta)
            pred_meta = base_meta + s_meta * (expert_meta - base_meta)

            meta_metrics = metrics(
                y_meta.detach().cpu().numpy(),
                pred_meta.detach().cpu().numpy(),
            )

            meta_info = {
                "mean_safety_gate": float(s_meta.mean().item()),
                "std_safety_gate": float(s_meta.std().item()),
                "mean_abs_safe_delta": float((pred_meta - base_meta).abs().mean().item()),
            }

        score = score_metric(meta_metrics, select_metric)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_meta_metrics = meta_metrics
            best_meta_info = meta_info
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"epoch={epoch:03d} "
            f"loss={epoch_loss / max(n_seen, 1):.6f} "
            f"meta_rmse={meta_metrics['rmse']:.6f} "
            f"meta_pearson={meta_metrics['pearson']:.6f} "
            f"meta_spearman={meta_metrics['spearman']:.6f} "
            f"s={meta_info['mean_safety_gate']:.4f}±{meta_info['std_safety_gate']:.4f} "
            f"delta={meta_info['mean_abs_safe_delta']:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    valid_metrics, valid_info = eval_safe_gate(
        model,
        feats_valid.float(),
        base_valid.float(),
        expert_valid.float(),
        y_valid.float(),
        feat_mean,
        feat_std,
    )

    test_metrics, test_info = eval_safe_gate(
        model,
        feats_test.float(),
        base_test.float(),
        expert_test.float(),
        y_test.float(),
        feat_mean,
        feat_std,
    )

    return {
        "model": model,
        "selected_epoch": best_epoch,
        "selected_meta_metrics": best_meta_metrics,
        "selected_meta_info": best_meta_info,
        "valid": valid_metrics,
        "valid_info": valid_info,
        "test": test_metrics,
        "test_info": test_info,
        "feat_mean": feat_mean.detach(),
        "feat_std": feat_std.detach(),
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
    print("C-MOPG-SAFEGATE — TRUE MULTI-SPLIT TEST")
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
    # Stage 1: matched tabular baseline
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
    # Stage 2: train gated-fusion expert
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: training gated-fusion biological expert")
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

    expert = train_gated_fusion(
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

    expert_model = expert["model"]

    pareto_alpha, pareto_alpha_table = select_pareto_alpha(
        expert_model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        valid_batch[3],
        epsilon=args.pareto_epsilon,
    )

    # Raw expert predictions/features.
    raw_valid_pred, raw_valid_feats, raw_valid_info = gated_expert_features(
        expert_model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        alpha=1.0,
    )

    raw_test_pred, raw_test_feats, raw_test_info = gated_expert_features(
        expert_model,
        x_bio_test,
        x_nr_test,
        base_test,
        alpha=1.0,
    )

    # Pareto expert predictions/features.
    pareto_valid_pred, pareto_valid_feats, pareto_valid_info = gated_expert_features(
        expert_model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        alpha=pareto_alpha,
    )

    pareto_test_pred, pareto_test_feats, pareto_test_info = gated_expert_features(
        expert_model,
        x_bio_test,
        x_nr_test,
        base_test,
        alpha=pareto_alpha,
    )

    gated_raw_valid = metrics(
        valid_batch[3].cpu().numpy(),
        raw_valid_pred.cpu().numpy(),
    )
    gated_raw_test = metrics(
        test_batch[3].cpu().numpy(),
        raw_test_pred.cpu().numpy(),
    )

    gated_pareto_valid = metrics(
        valid_batch[3].cpu().numpy(),
        pareto_valid_pred.cpu().numpy(),
    )
    gated_pareto_test = metrics(
        test_batch[3].cpu().numpy(),
        pareto_test_pred.cpu().numpy(),
    )

    print("\nGATED-FUSION EXPERT PERFORMANCE")
    print(json.dumps({
        "raw": {"valid": gated_raw_valid, "test": gated_raw_test},
        "pareto": {"alpha": pareto_alpha, "valid": gated_pareto_valid, "test": gated_pareto_test},
    }, indent=2))

    # ------------------------------------------------------------
    # Stage 3: train SafeGate on validation only
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 3: training SafeGate over raw gated-fusion expert")
    print("=" * 100)

    safe_raw = train_safe_gate(
        feats_valid=raw_valid_feats,
        base_valid=base_valid,
        expert_valid=raw_valid_pred,
        y_valid=valid_batch[3],
        feats_test=raw_test_feats,
        base_test=base_test,
        expert_test=raw_test_pred,
        y_test=test_batch[3],
        seed=args.seed,
        select_metric=args.select_metric,
        epochs=args.safe_epochs,
        batch_size=args.safe_batch_size,
        lr=args.safe_lr,
        weight_decay=args.safe_weight_decay,
        trust_l1=args.safe_trust_l1,
        meta_valid_fraction=args.meta_valid_fraction,
    )

    print("\n" + "=" * 100)
    print("STAGE 4: training SafeGate over Pareto gated-fusion expert")
    print("=" * 100)

    safe_pareto = train_safe_gate(
        feats_valid=pareto_valid_feats,
        base_valid=base_valid,
        expert_valid=pareto_valid_pred,
        y_valid=valid_batch[3],
        feats_test=pareto_test_feats,
        base_test=base_test,
        expert_test=pareto_test_pred,
        y_test=test_batch[3],
        seed=args.seed + 17,
        select_metric=args.select_metric,
        epochs=args.safe_epochs,
        batch_size=args.safe_batch_size,
        lr=args.safe_lr,
        weight_decay=args.safe_weight_decay,
        trust_l1=args.safe_trust_l1,
        meta_valid_fraction=args.meta_valid_fraction,
    )

    result = {
        "split": args.split,
        "seed": args.seed,
        "mode": "safe_gate_filtered",
        "missing_mode": args.missing_mode,
        "matched_tabular": True,
        "expert": "local_gated_fusion_filtered",
        "uses_validation_only_safety_gate": True,
        "select_metric": args.select_metric,
        "pareto_epsilon": args.pareto_epsilon,
        "safe_epochs": args.safe_epochs,
        "safe_lr": args.safe_lr,
        "safe_weight_decay": args.safe_weight_decay,
        "safe_trust_l1": args.safe_trust_l1,
        "meta_valid_fraction": args.meta_valid_fraction,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "gated_fusion_raw": {
            "valid": gated_raw_valid,
            "test": gated_raw_test,
            "valid_info": raw_valid_info,
            "test_info": raw_test_info,
        },
        "gated_fusion_pareto": {
            "selected_alpha": pareto_alpha,
            "valid": gated_pareto_valid,
            "test": gated_pareto_test,
            "valid_info": pareto_valid_info,
            "test_info": pareto_test_info,
            "alpha_table": pareto_alpha_table,
        },
        "safe_gate_raw": {
            "selected_epoch": safe_raw["selected_epoch"],
            "selected_meta_metrics": safe_raw["selected_meta_metrics"],
            "selected_meta_info": safe_raw["selected_meta_info"],
            "valid": safe_raw["valid"],
            "valid_info": safe_raw["valid_info"],
            "test": safe_raw["test"],
            "test_info": safe_raw["test_info"],
        },
        "safe_gate_pareto": {
            "selected_epoch": safe_pareto["selected_epoch"],
            "selected_meta_metrics": safe_pareto["selected_meta_metrics"],
            "selected_meta_info": safe_pareto["selected_meta_info"],
            "valid": safe_pareto["valid"],
            "valid_info": safe_pareto["valid_info"],
            "test": safe_pareto["test"],
            "test_info": safe_pareto["test_info"],
        },
        "input_dims": {
            "safe_gate_dim": int(raw_valid_feats.size(1)),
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

    eps_tag = str(args.pareto_epsilon).replace(".", "p")
    l1_tag = str(args.safe_trust_l1).replace(".", "p")

    out_path = outputs / (
        f"safe_gate_filtered_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}_l1{l1_tag}.json"
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\nFINAL SAFEGATE RESULT")
    print(json.dumps(result, indent=2))
    print(f"\nSaved result: {out_path}")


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

    parser.add_argument("--safe_epochs", type=int, default=120)
    parser.add_argument("--safe_batch_size", type=int, default=8192)
    parser.add_argument("--safe_lr", type=float, default=1e-3)
    parser.add_argument("--safe_weight_decay", type=float, default=1e-4)
    parser.add_argument("--safe_trust_l1", type=float, default=0.0005)
    parser.add_argument("--meta_valid_fraction", type=float, default=0.25)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
