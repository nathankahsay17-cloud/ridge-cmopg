import argparse
import json
from pathlib import Path
from itertools import product

import numpy as np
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
from .train_rsf_pareto import (
    train_raw_residual,
    select_pareto_alpha,
    eval_residual,
)


@torch.no_grad()
def predict_residual(model, x, base_pred, alpha=1.0):
    model.eval()
    residual, _ = model(x)
    pred = base_pred.reshape(-1) + float(alpha) * residual.reshape(-1)
    return pred.detach().cpu().numpy().reshape(-1)


def generate_weight_grid(k, step=0.05):
    """
    Generate nonnegative weights that sum to 1.
    Example with k=4, step=0.05 gives integer grid over 20 units.
    """
    units = int(round(1.0 / step))

    def rec(prefix, remaining, slots):
        if slots == 1:
            yield prefix + [remaining]
        else:
            for i in range(remaining + 1):
                yield from rec(prefix + [i], remaining - i, slots - 1)

    for ints in rec([], units, k):
        yield np.array(ints, dtype=float) / units


def stack_score(m, tab_rmse, rmse_penalty_weight=20.0):
    """
    Reward ranking/correlation while penalizing RMSE worse than tabular.
    """
    rmse_excess = max(0.0, m["rmse"] - tab_rmse)
    return m["spearman"] + m["pearson"] - rmse_penalty_weight * rmse_excess


def select_stack_weights(
    valid_y,
    valid_pred_dict,
    tab_valid_rmse,
    step=0.05,
    rmse_penalty_weight=20.0,
):
    """
    Choose ensemble weights on validation only.

    Components are intentionally real predictors only:
      - tabular
      - bio_raw
      - bio_pareto
      - no_reaction_pareto

    Shuffled controls are not included.
    """
    names = list(valid_pred_dict.keys())
    preds = [valid_pred_dict[n] for n in names]

    best = None
    rows = []

    for w in generate_weight_grid(len(names), step=step):
        pred = np.zeros_like(preds[0], dtype=float)

        for wi, pi in zip(w, preds):
            pred += wi * pi

        m = metrics(valid_y, pred)
        s = stack_score(m, tab_valid_rmse, rmse_penalty_weight=rmse_penalty_weight)

        row = {
            "weights": {n: float(wi) for n, wi in zip(names, w)},
            "rmse": m["rmse"],
            "mae": m["mae"],
            "pearson": m["pearson"],
            "spearman": m["spearman"],
            "score": s,
        }
        rows.append(row)

        key = (
            s,
            m["spearman"],
            m["pearson"],
            -m["rmse"],
        )

        if best is None or key > best["key"]:
            best = {
                "key": key,
                "weights": row["weights"],
                "metrics": m,
                "score": s,
            }

    return best, rows


def apply_stack(pred_dict, weights):
    pred = None

    for name, w in weights.items():
        if pred is None:
            pred = float(w) * pred_dict[name]
        else:
            pred = pred + float(w) * pred_dict[name]

    return pred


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

    modes = [
        "local_bio_filtered",
        "local_no_reaction_filtered",
        "local_shuffled_filtered",
        "local_degree_shuffled_filtered",
    ]

    print("=" * 100)
    print("C-MOPG-RSF-STACK")
    print("=" * 100)
    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Weight grid step: {args.stack_step}")
    print(f"RMSE penalty weight: {args.rmse_penalty_weight}")
    print(f"Pareto epsilon: {args.pareto_epsilon}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")

    # ------------------------------------------------------------------
    # Stage 1: shared matched tabular model
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: TRAINING SHARED TABULAR MODEL")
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

    y_train = train_batch[3]
    y_valid = valid_batch[3]
    y_test = test_batch[3]

    y_valid_np = y_valid.cpu().numpy().reshape(-1)
    y_test_np = y_test.cpu().numpy().reshape(-1)

    tab_valid_pred = base_valid.cpu().numpy().reshape(-1)
    tab_test_pred = base_test.cpu().numpy().reshape(-1)

    tab_valid = metrics(y_valid_np, tab_valid_pred)
    tab_test = metrics(y_test_np, tab_test_pred)

    print("\nTABULAR PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    # ------------------------------------------------------------------
    # Stage 2: train all graph modes
    # ------------------------------------------------------------------
    mode_results = {}
    valid_preds = {
        "tabular": tab_valid_pred,
    }
    test_preds = {
        "tabular": tab_test_pred,
    }

    for mode in modes:
        print("\n" + "=" * 100)
        print(f"TRAINING MODE: {mode}")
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
            y_train=y_train,
            base_train=base_train,
            x_valid=x_valid,
            y_valid=y_valid,
            base_valid=base_valid,
            x_test=x_test,
            y_test=y_test,
            base_test=base_test,
            residual_epochs=args.residual_epochs,
            select_metric=args.select_metric,
            seed=args.seed,
        )

        model = trained["model"]

        raw_valid_pred = predict_residual(model, x_valid, base_valid, alpha=1.0)
        raw_test_pred = predict_residual(model, x_test, base_test, alpha=1.0)

        raw_valid = metrics(y_valid_np, raw_valid_pred)
        raw_test = metrics(y_test_np, raw_test_pred)

        pareto_alpha, pareto_valid, pareto_table = select_pareto_alpha(
            model,
            x_valid,
            base_valid,
            y_valid,
            epsilon=args.pareto_epsilon,
        )

        pareto_valid_pred = predict_residual(model, x_valid, base_valid, alpha=pareto_alpha)
        pareto_test_pred = predict_residual(model, x_test, base_test, alpha=pareto_alpha)

        pareto_valid_check = metrics(y_valid_np, pareto_valid_pred)
        pareto_test = metrics(y_test_np, pareto_test_pred)

        mode_results[mode] = {
            "selected_epoch": trained["selected_epoch"],
            "selected_valid_metrics": trained["selected_valid_metrics"],
            "raw": {
                "valid": raw_valid,
                "test": raw_test,
            },
            "pareto": {
                "selected_alpha": pareto_alpha,
                "valid": pareto_valid_check,
                "test": pareto_test,
                "alpha_table": pareto_table,
            },
        }

        # Candidate real predictors for stacking.
        if mode == "local_bio_filtered":
            valid_preds["bio_raw"] = raw_valid_pred
            test_preds["bio_raw"] = raw_test_pred

            valid_preds["bio_pareto"] = pareto_valid_pred
            test_preds["bio_pareto"] = pareto_test_pred

        if mode == "local_no_reaction_filtered":
            valid_preds["no_reaction_pareto"] = pareto_valid_pred
            test_preds["no_reaction_pareto"] = pareto_test_pred

        # Controls are kept for reporting only, not stacked.
        if mode == "local_shuffled_filtered":
            valid_preds["shuffled_pareto_control"] = pareto_valid_pred
            test_preds["shuffled_pareto_control"] = pareto_test_pred

        if mode == "local_degree_shuffled_filtered":
            valid_preds["degree_shuffled_pareto_control"] = pareto_valid_pred
            test_preds["degree_shuffled_pareto_control"] = pareto_test_pred

    # ------------------------------------------------------------------
    # Stage 3: validation-stacked ensemble
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 3: VALIDATION STACKING")
    print("=" * 100)

    stack_valid_components = {
        "tabular": valid_preds["tabular"],
        "bio_raw": valid_preds["bio_raw"],
        "bio_pareto": valid_preds["bio_pareto"],
        "no_reaction_pareto": valid_preds["no_reaction_pareto"],
    }

    stack_test_components = {
        "tabular": test_preds["tabular"],
        "bio_raw": test_preds["bio_raw"],
        "bio_pareto": test_preds["bio_pareto"],
        "no_reaction_pareto": test_preds["no_reaction_pareto"],
    }

    best_stack, stack_grid = select_stack_weights(
        valid_y=y_valid_np,
        valid_pred_dict=stack_valid_components,
        tab_valid_rmse=tab_valid["rmse"],
        step=args.stack_step,
        rmse_penalty_weight=args.rmse_penalty_weight,
    )

    stack_valid_pred = apply_stack(stack_valid_components, best_stack["weights"])
    stack_test_pred = apply_stack(stack_test_components, best_stack["weights"])

    stack_valid = metrics(y_valid_np, stack_valid_pred)
    stack_test = metrics(y_test_np, stack_test_pred)

    print("\nBEST STACK WEIGHTS")
    print(json.dumps(best_stack["weights"], indent=2))
    print("\nSTACK PERFORMANCE")
    print(json.dumps({"valid": stack_valid, "test": stack_test}, indent=2))

    # ------------------------------------------------------------------
    # Build report
    # ------------------------------------------------------------------
    report = {
        "split": args.split,
        "seed": args.seed,
        "mode": "rsf_stack",
        "missing_mode": args.missing_mode,
        "select_metric": args.select_metric,
        "stack_step": args.stack_step,
        "rmse_penalty_weight": args.rmse_penalty_weight,
        "pareto_epsilon": args.pareto_epsilon,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "mode_results": mode_results,
        "stack": {
            "components": list(stack_valid_components.keys()),
            "weights": best_stack["weights"],
            "selected_valid_metrics": best_stack["metrics"],
            "valid": stack_valid,
            "test": stack_test,
        },
    }

    step_tag = str(args.stack_step).replace(".", "p")
    eps_tag = str(args.pareto_epsilon).replace(".", "p")

    out_path = outputs / (
        f"rsf_stack_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}_step{step_tag}_eps{eps_tag}.json"
    )

    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))

    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])

    parser.add_argument("--pareto_epsilon", type=float, default=0.00025)
    parser.add_argument("--stack_step", type=float, default=0.05)
    parser.add_argument("--rmse_penalty_weight", type=float, default=20.0)

    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
