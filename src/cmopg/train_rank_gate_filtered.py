import argparse
import json
from pathlib import Path
from collections import defaultdict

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


class RankPairSampler:
    """
    Samples same-cell-line gene pairs for ranking loss.

    For a pair (i, j), the ranking loss encourages:
      if y_j > y_i, then pred_j > pred_i.

    This preserves the numeric dependency-score ordering.
    """

    def __init__(
        self,
        cell_idx,
        y,
        base_pred,
        min_y_diff=0.02,
        hard_margin=0.005,
        seed=42,
    ):
        self.cell_idx = cell_idx.detach().cpu().long().numpy().reshape(-1)
        self.y = y.detach().cpu().float().numpy().reshape(-1)
        self.base_pred = base_pred.detach().cpu().float().numpy().reshape(-1)
        self.min_y_diff = float(min_y_diff)
        self.hard_margin = float(hard_margin)
        self.rng = np.random.default_rng(seed)

        groups = defaultdict(list)

        for i, c in enumerate(self.cell_idx):
            groups[int(c)].append(i)

        self.groups = [
            np.asarray(v, dtype=np.int64)
            for v in groups.values()
            if len(v) >= 2
        ]

        if not self.groups:
            raise RuntimeError("No cell-line groups with at least two examples for ranking loss.")

        print(f"RankPairSampler: {len(self.groups):,} cell-line groups available.")

    def _sample_one_pair(self):
        group = self.groups[self.rng.integers(0, len(self.groups))]

        # Try a few times to get sufficiently separated labels.
        for _ in range(10):
            a, b = self.rng.choice(group, size=2, replace=False)
            if abs(self.y[b] - self.y[a]) >= self.min_y_diff:
                return int(a), int(b)

        # Fallback: return any pair.
        a, b = self.rng.choice(group, size=2, replace=False)
        return int(a), int(b)

    def _is_hard_pair(self, a, b):
        y_diff = self.y[b] - self.y[a]
        if abs(y_diff) < self.min_y_diff:
            return False

        s = 1.0 if y_diff > 0 else -1.0
        base_margin = s * (self.base_pred[b] - self.base_pred[a])

        # Hard if tabular is wrong or only weakly correct.
        return base_margin < self.hard_margin

    def sample(self, n_pairs=40000, hard_fraction=0.50):
        n_pairs = int(n_pairs)
        n_hard = int(round(n_pairs * float(hard_fraction)))
        n_rand = n_pairs - n_hard

        pairs_a = []
        pairs_b = []

        # Random pairs.
        for _ in range(n_rand):
            a, b = self._sample_one_pair()
            pairs_a.append(a)
            pairs_b.append(b)

        # Hard-ish pairs: oversample attempts.
        hard_added = 0
        attempts = 0
        max_attempts = max(1000, n_hard * 20)

        while hard_added < n_hard and attempts < max_attempts:
            attempts += 1
            a, b = self._sample_one_pair()

            if self._is_hard_pair(a, b):
                pairs_a.append(a)
                pairs_b.append(b)
                hard_added += 1

        # If not enough hard pairs, fill with random.
        while hard_added < n_hard:
            a, b = self._sample_one_pair()
            pairs_a.append(a)
            pairs_b.append(b)
            hard_added += 1

        return (
            torch.tensor(pairs_a, dtype=torch.long),
            torch.tensor(pairs_b, dtype=torch.long),
        )


def pairwise_rank_loss(pred, y, pair_a, pair_b, tau=0.05):
    """
    Smooth pairwise ranking loss.

    For each pair:
      y_b - y_a defines the desired order.
      pred_b - pred_a should have the same sign.

    Lower tau makes the ranking penalty sharper.
    """
    pred = pred.reshape(-1)
    y = y.reshape(-1)

    ya = y[pair_a]
    yb = y[pair_b]

    pa = pred[pair_a]
    pb = pred[pair_b]

    y_diff = yb - ya
    sign = torch.sign(y_diff)

    keep = sign != 0

    if keep.sum() == 0:
        return pred.new_tensor(0.0)

    sign = sign[keep]
    margin = sign * (pb[keep] - pa[keep])

    # Minimize when margin is positive.
    loss = F.softplus(-margin / float(tau)).mean() * float(tau)

    return loss


class RankGateResidual(nn.Module):
    """
    C-MOPG-RankGate.

    It learns:
      - reaction-specific biological residual
      - no-reaction biological residual
      - mix gate between those two branches
      - trust gate controlling whether biological correction should be used

    Final prediction:
      y_hat = tabular + trust_gate * scale *
              [mix_gate * reaction_residual + (1 - mix_gate) * no_reaction_residual]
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

        # Gate input = bio input + no-reaction input + base prediction + branch residuals.
        gate_in_dim = bio_dim + nr_dim + 3

        self.mix_gate = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 1),
        )

        self.trust_gate = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 1),
        )

        self.residual_logit = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x_bio, x_nr, base_pred):
        base_col = base_pred.reshape(-1, 1).float()

        bio_r = self.bio_branch(x_bio.float()).squeeze(-1)
        nr_r = self.nr_branch(x_nr.float()).squeeze(-1)

        gate_input = torch.cat(
            [
                x_bio.float(),
                x_nr.float(),
                base_col,
                bio_r.reshape(-1, 1),
                nr_r.reshape(-1, 1),
            ],
            dim=1,
        )

        mix = torch.sigmoid(self.mix_gate(gate_input)).squeeze(-1)
        trust = torch.sigmoid(self.trust_gate(gate_input)).squeeze(-1)

        scale = 0.50 * torch.sigmoid(self.residual_logit)

        fused_residual = mix * bio_r + (1.0 - mix) * nr_r
        correction = trust * scale * fused_residual

        pred = base_pred.reshape(-1) + correction.reshape(-1)

        return pred, correction, mix, trust, scale


@torch.no_grad()
def eval_rank_gate(model, x_bio, x_nr, base_pred, y, alpha=1.0):
    model.eval()

    pred_raw, correction, mix, trust, scale = model(
        x_bio,
        x_nr,
        base_pred,
    )

    pred = base_pred.reshape(-1) + float(alpha) * (
        pred_raw.reshape(-1) - base_pred.reshape(-1)
    )

    m = metrics(
        y.detach().cpu().numpy(),
        pred.detach().cpu().numpy(),
    )

    info = {
        "mean_mix_gate": float(mix.detach().cpu().mean().item()),
        "std_mix_gate": float(mix.detach().cpu().std().item()),
        "mean_trust_gate": float(trust.detach().cpu().mean().item()),
        "std_trust_gate": float(trust.detach().cpu().std().item()),
        "mean_scale": float(scale.detach().cpu().item()),
        "mean_abs_correction": float(correction.detach().cpu().abs().mean().item()),
    }

    return m, info


def select_pareto_alpha(
    model,
    x_bio_valid,
    x_nr_valid,
    base_valid,
    y_valid,
    epsilon=0.00025,
):
    alpha_grid = [
        0.00,
        0.01, 0.02, 0.03, 0.04, 0.05,
        0.08, 0.10, 0.12, 0.15, 0.18,
        0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.60, 0.70, 0.80,
        0.90, 1.00,
    ]

    tab_metrics, _ = eval_rank_gate(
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
        m, info = eval_rank_gate(
            model,
            x_bio_valid,
            x_nr_valid,
            base_valid,
            y_valid,
            alpha=alpha,
        )

        rows.append({
            "alpha": alpha,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "pearson": m["pearson"],
            "spearman": m["spearman"],
            "rmse_ok": bool(m["rmse"] <= rmse_limit),
            "tab_rmse": tab_rmse,
            "rmse_limit": rmse_limit,
            **info,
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

    print("\nPARETO ALPHA SELECTION FOR RANKGATE")
    print("-" * 130)
    print(f"Validation tabular RMSE: {tab_rmse:.6f}")
    print(f"Validation RMSE limit:   {rmse_limit:.6f}")
    print(f"Epsilon:                 {epsilon}")
    print(f"{'alpha':<8} {'rmse':<10} {'ok':<6} {'pearson':<10} {'spearman':<10} {'mix':<8} {'trust':<8}")
    print("-" * 130)

    for r in rows:
        ok = "yes" if r["rmse_ok"] else "no"
        mark = "<-- selected" if r["alpha"] == best["alpha"] else ""

        print(
            f"{r['alpha']:<8.2f} "
            f"{r['rmse']:<10.6f} "
            f"{ok:<6} "
            f"{r['pearson']:<10.6f} "
            f"{r['spearman']:<10.6f} "
            f"{r['mean_mix_gate']:<8.4f} "
            f"{r['mean_trust_gate']:<8.4f} "
            f"{mark}"
        )

    return best["alpha"], rows


def train_rank_gate(
    x_bio_train,
    x_nr_train,
    y_train,
    base_train,
    train_cell_idx,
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
    rank_weight=0.05,
    rank_pairs=40000,
    hard_fraction=0.50,
    rank_tau=0.05,
    min_y_diff=0.02,
    hard_margin=0.005,
    trust_l1=0.00005,
):
    set_seed(seed)

    model = RankGateResidual(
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

    sampler = RankPairSampler(
        cell_idx=train_cell_idx,
        y=y_train,
        base_pred=base_train,
        min_y_diff=min_y_diff,
        hard_margin=hard_margin,
        seed=seed,
    )

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid = None
    best_info = None

    print("\nSTAGE 3: training C-MOPG-RankGate")
    print(f"Bio input dim:         {x_bio_train.size(1)}")
    print(f"No-reaction input dim: {x_nr_train.size(1)}")
    print(f"Selection metric:      {select_metric}")
    print(f"Rank weight:           {rank_weight}")
    print(f"Rank pairs/epoch:      {rank_pairs}")
    print(f"Hard fraction:         {hard_fraction}")
    print(f"Rank tau:              {rank_tau}")
    print(f"Min y diff:            {min_y_diff}")
    print(f"Hard margin:           {hard_margin}")
    print(f"Trust L1:              {trust_l1}")

    y_train_flat = y_train.reshape(-1)

    for epoch in range(1, residual_epochs + 1):
        model.train()
        opt.zero_grad()

        pred, correction, mix, trust, scale = model(
            x_bio_train,
            x_nr_train,
            base_train,
        )

        mse_loss = F.mse_loss(pred.reshape(-1), y_train_flat)

        pair_a, pair_b = sampler.sample(
            n_pairs=rank_pairs,
            hard_fraction=hard_fraction,
        )

        pair_a = pair_a.to(pred.device)
        pair_b = pair_b.to(pred.device)

        r_loss = pairwise_rank_loss(
            pred=pred,
            y=y_train_flat,
            pair_a=pair_a,
            pair_b=pair_b,
            tau=rank_tau,
        )

        # Conservative gate/scale regularization.
        scale_reg = 0.001 * scale.pow(2)
        trust_reg = float(trust_l1) * trust.mean()

        loss = mse_loss + float(rank_weight) * r_loss + scale_reg + trust_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        valid_metrics, info = eval_rank_gate(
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
            best_info = info
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"epoch={epoch:03d} "
            f"loss={loss.item():.5f} "
            f"mse={mse_loss.item():.5f} "
            f"rank={r_loss.item():.5f} "
            f"valid_rmse={valid_metrics['rmse']:.6f} "
            f"valid_pearson={valid_metrics['pearson']:.6f} "
            f"valid_spearman={valid_metrics['spearman']:.6f} "
            f"mix={info['mean_mix_gate']:.4f} "
            f"trust={info['mean_trust_gate']:.4f} "
            f"scale={info['mean_scale']:.6f} "
            f"corr={info['mean_abs_correction']:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    raw_valid, raw_valid_info = eval_rank_gate(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        y_valid,
        alpha=1.0,
    )

    raw_test, raw_test_info = eval_rank_gate(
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
        "selected_gate_info": best_info,
        "raw_valid": raw_valid,
        "raw_test": raw_test,
        "raw_valid_info": raw_valid_info,
        "raw_test_info": raw_test_info,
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
    print("C-MOPG-RANKGATE — TRUE MULTI-SPLIT TEST")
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
    # Stage 2: biological inputs
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: building reaction and no-reaction biological inputs")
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

    trained = train_rank_gate(
        x_bio_train=x_bio_train,
        x_nr_train=x_nr_train,
        y_train=train_batch[3],
        base_train=base_train,
        train_cell_idx=train_batch[0],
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
        rank_weight=args.rank_weight,
        rank_pairs=args.rank_pairs,
        hard_fraction=args.hard_fraction,
        rank_tau=args.rank_tau,
        min_y_diff=args.min_y_diff,
        hard_margin=args.hard_margin,
        trust_l1=args.trust_l1,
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

    pareto_valid, pareto_valid_info = eval_rank_gate(
        model,
        x_bio_valid,
        x_nr_valid,
        base_valid,
        valid_batch[3],
        alpha=pareto_alpha,
    )

    pareto_test, pareto_test_info = eval_rank_gate(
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
        "mode": "rank_gate_filtered",
        "missing_mode": args.missing_mode,
        "matched_tabular": True,
        "uses_reaction_specific_branch": True,
        "uses_no_reaction_branch": True,
        "uses_pairwise_rank_loss": True,
        "hub_filtered": True,
        "cell_specific_context": False,
        "select_metric": args.select_metric,
        "pareto_epsilon": args.pareto_epsilon,
        "rank_weight": args.rank_weight,
        "rank_pairs": args.rank_pairs,
        "hard_fraction": args.hard_fraction,
        "rank_tau": args.rank_tau,
        "min_y_diff": args.min_y_diff,
        "hard_margin": args.hard_margin,
        "trust_l1": args.trust_l1,
        "selected_epoch": trained["selected_epoch"],
        "selected_valid_metrics": trained["selected_valid_metrics"],
        "selected_gate_info": trained["selected_gate_info"],
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "rank_gate_raw": {
            "valid": trained["raw_valid"],
            "test": trained["raw_test"],
            "valid_info": trained["raw_valid_info"],
            "test_info": trained["raw_test_info"],
        },
        "rank_gate_pareto": {
            "selected_alpha": pareto_alpha,
            "valid": pareto_valid,
            "test": pareto_test,
            "valid_info": pareto_valid_info,
            "test_info": pareto_test_info,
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

    eps_tag = str(args.pareto_epsilon).replace(".", "p")
    rw_tag = str(args.rank_weight).replace(".", "p")
    pairs_tag = str(args.rank_pairs)

    out_path = outputs / (
        f"rank_gate_filtered_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}_rw{rw_tag}_pairs{pairs_tag}.json"
    )

    model_path = outputs / (
        f"rank_gate_filtered_model_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}_rw{rw_tag}_pairs{pairs_tag}.pt"
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    torch.save(model.state_dict(), model_path)

    print("\nFINAL RANKGATE RESULT")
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

    parser.add_argument("--rank_weight", type=float, default=0.05)
    parser.add_argument("--rank_pairs", type=int, default=40000)
    parser.add_argument("--hard_fraction", type=float, default=0.50)
    parser.add_argument("--rank_tau", type=float, default=0.05)
    parser.add_argument("--min_y_diff", type=float, default=0.02)
    parser.add_argument("--hard_margin", type=float, default=0.005)
    parser.add_argument("--trust_l1", type=float, default=0.00005)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
