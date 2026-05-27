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


def _bincount(values, minlength):
    if values.numel() == 0:
        return torch.zeros(minlength, dtype=torch.float)
    return torch.bincount(values.long().cpu(), minlength=minlength).float()


def build_gene_coverage_features(data):
    """
    Gene-level coverage/reliability features.

    These features tell the trust gate whether local biology is likely reliable
    for each target gene.

    Output shape:
      [num_genes, 12]

    Features:
      0  log1p(PPI degree)
      1  log1p(pathway membership count)
      2  log1p(reaction membership count)
      3  log1p(co-reaction neighbor mass)
      4  log1p(mean reaction gene count)
      5  log1p(max reaction gene count)
      6  log1p(mean reaction pathway count)
      7  log1p(max reaction pathway count)
      8  has reaction edge
      9  has pathway edge
      10 log1p(reaction_count / (pathway_count + 1))
      11 log1p(gene feature norm)
    """
    num_genes = data["gene"].x.size(0)
    out = torch.zeros((num_genes, 12), dtype=torch.float)

    # ------------------------------------------------------------
    # PPI degree
    # ------------------------------------------------------------
    ppi_degree = torch.zeros(num_genes, dtype=torch.float)

    for etype in [
        ("gene", "interacts", "gene"),
        ("gene", "rev_interacts", "gene"),
    ]:
        if etype in data.edge_types and data[etype].edge_index.numel() > 0:
            ei = data[etype].edge_index.long().cpu()
            ppi_degree += _bincount(ei[0], num_genes)
            ppi_degree += _bincount(ei[1], num_genes)

    # ------------------------------------------------------------
    # Direct pathway membership
    # ------------------------------------------------------------
    pathway_count = torch.zeros(num_genes, dtype=torch.float)

    if ("gene", "in_pathway", "pathway") in data.edge_types:
        ei = data["gene", "in_pathway", "pathway"].edge_index.long().cpu()
        if ei.numel() > 0:
            pathway_count += _bincount(ei[0], num_genes)

    # ------------------------------------------------------------
    # Reaction membership and reaction quality statistics
    # ------------------------------------------------------------
    reaction_count = torch.zeros(num_genes, dtype=torch.float)
    co_reaction_mass = torch.zeros(num_genes, dtype=torch.float)

    mean_reaction_gene_count = torch.zeros(num_genes, dtype=torch.float)
    max_reaction_gene_count = torch.zeros(num_genes, dtype=torch.float)

    mean_reaction_pathway_count = torch.zeros(num_genes, dtype=torch.float)
    max_reaction_pathway_count = torch.zeros(num_genes, dtype=torch.float)

    if "reaction" in data.node_types:
        num_reactions = data["reaction"].x.size(0)
    else:
        num_reactions = 0

    reaction_gene_count = torch.zeros(num_reactions, dtype=torch.float)
    reaction_pathway_count = torch.zeros(num_reactions, dtype=torch.float)

    ge = None

    if num_reactions > 0 and ("gene", "participates_in_reaction", "reaction") in data.edge_types:
        ge = data["gene", "participates_in_reaction", "reaction"].edge_index.long().cpu()

        if ge.numel() > 0:
            reaction_gene_count = _bincount(ge[1], num_reactions)
            reaction_count = _bincount(ge[0], num_genes)

    if num_reactions > 0 and ("reaction", "belongs_to_pathway", "pathway") in data.edge_types:
        rp = data["reaction", "belongs_to_pathway", "pathway"].edge_index.long().cpu()

        if rp.numel() > 0:
            reaction_pathway_count = _bincount(rp[0], num_reactions)

    if ge is not None and ge.numel() > 0:
        sum_rg = torch.zeros(num_genes, dtype=torch.float)
        sum_rp = torch.zeros(num_genes, dtype=torch.float)

        max_rg = torch.zeros(num_genes, dtype=torch.float)
        max_rp = torch.zeros(num_genes, dtype=torch.float)

        for i in range(ge.size(1)):
            g = int(ge[0, i])
            r = int(ge[1, i])

            rg = float(reaction_gene_count[r])
            rp = float(reaction_pathway_count[r]) if reaction_pathway_count.numel() > 0 else 0.0

            sum_rg[g] += rg
            sum_rp[g] += rp
            co_reaction_mass[g] += max(rg - 1.0, 0.0)

            if rg > max_rg[g]:
                max_rg[g] = rg

            if rp > max_rp[g]:
                max_rp[g] = rp

        denom = reaction_count.clamp_min(1.0)

        mean_reaction_gene_count = sum_rg / denom
        mean_reaction_pathway_count = sum_rp / denom
        max_reaction_gene_count = max_rg
        max_reaction_pathway_count = max_rp

    # ------------------------------------------------------------
    # Gene feature norm
    # ------------------------------------------------------------
    if "gene" in data.node_types and hasattr(data["gene"], "x"):
        gene_norm = data["gene"].x.float().cpu().norm(dim=1)
    else:
        gene_norm = torch.zeros(num_genes, dtype=torch.float)

    # ------------------------------------------------------------
    # Assemble features
    # ------------------------------------------------------------
    out[:, 0] = torch.log1p(ppi_degree)
    out[:, 1] = torch.log1p(pathway_count)
    out[:, 2] = torch.log1p(reaction_count)
    out[:, 3] = torch.log1p(co_reaction_mass)
    out[:, 4] = torch.log1p(mean_reaction_gene_count)
    out[:, 5] = torch.log1p(max_reaction_gene_count)
    out[:, 6] = torch.log1p(mean_reaction_pathway_count)
    out[:, 7] = torch.log1p(max_reaction_pathway_count)
    out[:, 8] = (reaction_count > 0).float()
    out[:, 9] = (pathway_count > 0).float()
    out[:, 10] = torch.log1p(reaction_count / (pathway_count + 1.0))
    out[:, 11] = torch.log1p(gene_norm)

    out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    print("Coverage feature matrix:", tuple(out.shape))
    print("Genes with reaction coverage:", int((reaction_count > 0).sum().item()), "/", num_genes)
    print("Genes with pathway coverage:", int((pathway_count > 0).sum().item()), "/", num_genes)

    return out


def make_pair_coverage_features(gene_cov_x, gene_idx):
    return gene_cov_x[gene_idx.long().cpu()].float()


class CoverageGateResidual(nn.Module):
    """
    C-MOPG-RSF-CoverageGate.

    Branches:
      - reaction-specific residual branch
      - no-reaction residual branch

    Gates:
      - mix_gate: chooses reaction vs no-reaction residual
      - trust_gate: chooses whether to use biological residual at all

    Prediction:
      y_hat = tabular + trust_gate * scale *
              [mix_gate * reaction_residual + (1 - mix_gate) * no_reaction_residual]
    """

    def __init__(self, bio_dim, nr_dim, cov_dim, hidden_dim=128, gate_hidden=64, dropout=0.10):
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

        # Inputs:
        # coverage features + base prediction + bio residual + no-reaction residual
        gate_in_dim = cov_dim + 3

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

    def forward(self, x_bio, x_nr, x_cov, base_pred):
        base_col = base_pred.reshape(-1, 1).float()

        bio_r = self.bio_branch(x_bio.float()).squeeze(-1)
        nr_r = self.nr_branch(x_nr.float()).squeeze(-1)

        gate_input = torch.cat(
            [
                x_cov.float(),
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
def eval_coverage_gate(model, x_bio, x_nr, x_cov, base_pred, y, alpha=1.0):
    model.eval()

    pred_raw, correction, mix, trust, scale = model(
        x_bio,
        x_nr,
        x_cov,
        base_pred,
    )

    pred = base_pred.reshape(-1) + float(alpha) * (pred_raw.reshape(-1) - base_pred.reshape(-1))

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
    x_cov_valid,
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

    tab_metrics, _ = eval_coverage_gate(
        model,
        x_bio_valid,
        x_nr_valid,
        x_cov_valid,
        base_valid,
        y_valid,
        alpha=0.0,
    )

    tab_rmse = tab_metrics["rmse"]
    rmse_limit = tab_rmse + float(epsilon)

    rows = []

    for alpha in alpha_grid:
        m, info = eval_coverage_gate(
            model,
            x_bio_valid,
            x_nr_valid,
            x_cov_valid,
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

    print("\nPARETO ALPHA SELECTION FOR COVERAGE GATE")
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


def train_coverage_gate(
    x_bio_train,
    x_nr_train,
    x_cov_train,
    y_train,
    base_train,
    x_bio_valid,
    x_nr_valid,
    x_cov_valid,
    y_valid,
    base_valid,
    x_bio_test,
    x_nr_test,
    x_cov_test,
    y_test,
    base_test,
    residual_epochs=30,
    select_metric="spearman",
    seed=42,
    trust_l1=0.0001,
):
    set_seed(seed)

    model = CoverageGateResidual(
        bio_dim=x_bio_train.size(1),
        nr_dim=x_nr_train.size(1),
        cov_dim=x_cov_train.size(1),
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
    best_info = None

    print("\nSTAGE 3: training C-MOPG-RSF-CoverageGate")
    print(f"Bio input dim:         {x_bio_train.size(1)}")
    print(f"No-reaction input dim: {x_nr_train.size(1)}")
    print(f"Coverage input dim:    {x_cov_train.size(1)}")
    print(f"Selection metric:      {select_metric}")
    print(f"Trust L1 regularizer:  {trust_l1}")

    for epoch in range(1, residual_epochs + 1):
        model.train()
        opt.zero_grad()

        pred, correction, mix, trust, scale = model(
            x_bio_train,
            x_nr_train,
            x_cov_train,
            base_train,
        )

        loss = F.mse_loss(pred.reshape(-1), y_train.reshape(-1))

        # Conservative regularization:
        # - keep residual scale small
        # - weakly discourage using biological correction everywhere
        loss = loss + 0.001 * scale.pow(2)
        loss = loss + float(trust_l1) * trust.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        valid_metrics, info = eval_coverage_gate(
            model,
            x_bio_valid,
            x_nr_valid,
            x_cov_valid,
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

    raw_valid, raw_valid_info = eval_coverage_gate(
        model,
        x_bio_valid,
        x_nr_valid,
        x_cov_valid,
        base_valid,
        y_valid,
        alpha=1.0,
    )

    raw_test, raw_test_info = eval_coverage_gate(
        model,
        x_bio_test,
        x_nr_test,
        x_cov_test,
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
    print("C-MOPG-RSF-COVERAGEGATE — TRUE MULTI-SPLIT TEST")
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
    # Stage 2: build reaction/no-reaction local inputs + coverage
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 2: building biological inputs and coverage features")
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

    gene_cov_x = build_gene_coverage_features(bio_data)

    x_bio_train = make_local_input(train_batch[2], train_batch[1], bio_gene_x, base_train)
    x_bio_valid = make_local_input(valid_batch[2], valid_batch[1], bio_gene_x, base_valid)
    x_bio_test = make_local_input(test_batch[2], test_batch[1], bio_gene_x, base_test)

    x_nr_train = make_local_input(train_batch[2], train_batch[1], nr_gene_x, base_train)
    x_nr_valid = make_local_input(valid_batch[2], valid_batch[1], nr_gene_x, base_valid)
    x_nr_test = make_local_input(test_batch[2], test_batch[1], nr_gene_x, base_test)

    x_cov_train = make_pair_coverage_features(gene_cov_x, train_batch[1])
    x_cov_valid = make_pair_coverage_features(gene_cov_x, valid_batch[1])
    x_cov_test = make_pair_coverage_features(gene_cov_x, test_batch[1])

    trained = train_coverage_gate(
        x_bio_train=x_bio_train,
        x_nr_train=x_nr_train,
        x_cov_train=x_cov_train,
        y_train=train_batch[3],
        base_train=base_train,
        x_bio_valid=x_bio_valid,
        x_nr_valid=x_nr_valid,
        x_cov_valid=x_cov_valid,
        y_valid=valid_batch[3],
        base_valid=base_valid,
        x_bio_test=x_bio_test,
        x_nr_test=x_nr_test,
        x_cov_test=x_cov_test,
        y_test=test_batch[3],
        base_test=base_test,
        residual_epochs=args.residual_epochs,
        select_metric=args.select_metric,
        seed=args.seed,
        trust_l1=args.trust_l1,
    )

    model = trained["model"]

    pareto_alpha, alpha_table = select_pareto_alpha(
        model,
        x_bio_valid,
        x_nr_valid,
        x_cov_valid,
        base_valid,
        valid_batch[3],
        epsilon=args.pareto_epsilon,
    )

    pareto_valid, pareto_valid_info = eval_coverage_gate(
        model,
        x_bio_valid,
        x_nr_valid,
        x_cov_valid,
        base_valid,
        valid_batch[3],
        alpha=pareto_alpha,
    )

    pareto_test, pareto_test_info = eval_coverage_gate(
        model,
        x_bio_test,
        x_nr_test,
        x_cov_test,
        base_test,
        test_batch[3],
        alpha=pareto_alpha,
    )

    result = {
        "split": args.split,
        "seed": args.seed,
        "mode": "coverage_gate_filtered",
        "missing_mode": args.missing_mode,
        "matched_tabular": True,
        "uses_reaction_specific_branch": True,
        "uses_no_reaction_branch": True,
        "uses_coverage_trust_gate": True,
        "hub_filtered": True,
        "cell_specific_context": False,
        "select_metric": args.select_metric,
        "pareto_epsilon": args.pareto_epsilon,
        "trust_l1": args.trust_l1,
        "selected_epoch": trained["selected_epoch"],
        "selected_valid_metrics": trained["selected_valid_metrics"],
        "selected_gate_info": trained["selected_gate_info"],
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "coverage_gate_raw": {
            "valid": trained["raw_valid"],
            "test": trained["raw_test"],
            "valid_info": trained["raw_valid_info"],
            "test_info": trained["raw_test_info"],
        },
        "coverage_gate_pareto": {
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
            "coverage_dim": int(x_cov_train.size(1)),
        },
        "hub_thresholds": {
            "max_reaction_genes": args.max_reaction_genes,
            "max_reaction_pathways": args.max_reaction_pathways,
            "max_pathway_genes": args.max_pathway_genes,
            "max_pathway_reactions": args.max_pathway_reactions,
        },
    }

    eps_tag = str(args.pareto_epsilon).replace(".", "p")
    trust_tag = str(args.trust_l1).replace(".", "p")

    out_path = outputs / (
        f"coverage_gate_filtered_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}_trust{trust_tag}.json"
    )

    model_path = outputs / (
        f"coverage_gate_filtered_model_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_eps{eps_tag}_trust{trust_tag}.pt"
    )

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    torch.save(model.state_dict(), model_path)

    print("\nFINAL COVERAGEGATE RESULT")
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
    parser.add_argument("--trust_l1", type=float, default=0.0001)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
