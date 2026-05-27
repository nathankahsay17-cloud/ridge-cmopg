import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .utils import load_config, ensure_dirs
from .train_residual_cmopg import (
    ResidualCMOPG,
    load_all_batches,
    train_tabular_stage,
    evaluate_tabular,
    evaluate_residual,
)
from .train_residual_ablation import (
    MISSING_MAP,
    set_seed,
    apply_missing_mode,
    shuffle_graph_edges,
    remove_cell_line_gene_edges,
    remove_gene_graph_stats,
)


def remove_reaction_layer(data):
    """
    Remove Reactome reaction/event nodes and all reaction-related edges.

    This creates the no-reaction control:
      gene-gene + gene-pathway only
    """
    data = copy.deepcopy(data)

    removed_edges = []
    for edge_type in list(data.edge_types):
        src, rel, dst = edge_type
        if src == "reaction" or dst == "reaction":
            try:
                del data[edge_type]
                removed_edges.append(edge_type)
            except Exception as e:
                print(f"Warning: could not remove edge type {edge_type}: {e}")

    if "reaction" in data.node_types:
        try:
            del data["reaction"]
            print("Removed reaction node type.")
        except Exception as e:
            print(f"Warning: could not remove reaction node type: {e}")

    print(f"Removed reaction edge types: {removed_edges}")
    print(f"Remaining node types: {data.node_types}")
    print(f"Remaining edge types: {data.edge_types}")

    return data




def degree_preserving_rewire_edge_index(edge_index, seed=42, swaps_per_edge=10, avoid_self_loops=False):
    """
    Degree-preserving edge randomization.

    For edges (src -> dst), this preserves:
      - source out-degree
      - destination in-degree

    It randomizes biological partners using double-edge swaps:
      (a,b), (c,d) -> (a,d), (c,b)
    """
    import random
    import torch

    if edge_index.numel() == 0 or edge_index.size(1) < 2:
        return edge_index

    rng = random.Random(seed)

    device = edge_index.device
    dtype = edge_index.dtype

    edges = [
        (int(edge_index[0, i]), int(edge_index[1, i]))
        for i in range(edge_index.size(1))
    ]

    edge_set = set(edges)

    target_swaps = max(1, len(edges) * swaps_per_edge)
    max_attempts = target_swaps * 30

    swaps = 0
    attempts = 0

    while swaps < target_swaps and attempts < max_attempts:
        attempts += 1

        i = rng.randrange(len(edges))
        j = rng.randrange(len(edges))

        if i == j:
            continue

        a, b = edges[i]
        c, d = edges[j]

        new1 = (a, d)
        new2 = (c, b)

        if avoid_self_loops and (new1[0] == new1[1] or new2[0] == new2[1]):
            continue

        if new1 == new2:
            continue

        if new1 in edge_set or new2 in edge_set:
            continue

        edge_set.remove((a, b))
        edge_set.remove((c, d))
        edge_set.add(new1)
        edge_set.add(new2)

        edges[i] = new1
        edges[j] = new2

        swaps += 1

    out = torch.tensor(edges, dtype=dtype, device=device).t().contiguous()
    print(f"Degree-preserving rewired {swaps:,} swaps over {len(edges):,} edges.")
    return out


def degree_preserving_shuffle_bio_graph(data, seed=42):
    """
    Degree-preserving shuffled biological graph control.

    This preserves node degrees for each biological relation but randomizes
    the actual biological partners.

    Forward/reverse edge pairs are kept consistent:
      gene -> gene and reverse
      gene -> pathway and reverse
      gene -> reaction and reverse
      reaction -> pathway and reverse
    """
    data = copy.deepcopy(data)

    edge_pairs = [
        (
            ("gene", "interacts", "gene"),
            ("gene", "rev_interacts", "gene"),
            True,
            101,
        ),
        (
            ("gene", "in_pathway", "pathway"),
            ("pathway", "has_gene", "gene"),
            False,
            202,
        ),
        (
            ("gene", "participates_in_reaction", "reaction"),
            ("reaction", "has_gene", "gene"),
            False,
            303,
        ),
        (
            ("reaction", "belongs_to_pathway", "pathway"),
            ("pathway", "has_reaction", "reaction"),
            False,
            404,
        ),
    ]

    for forward, reverse, avoid_self_loops, offset in edge_pairs:
        if forward not in data.edge_types:
            print(f"Skipping missing edge type: {forward}")
            continue

        print(f"Degree-preserving shuffle for {forward}")
        new_edge_index = degree_preserving_rewire_edge_index(
            data[forward].edge_index,
            seed=seed + offset,
            swaps_per_edge=10,
            avoid_self_loops=avoid_self_loops,
        )

        data[forward].edge_index = new_edge_index

        if reverse in data.edge_types:
            data[reverse].edge_index = new_edge_index.flip(0).contiguous()
            print(f"Updated reverse edge type: {reverse}")
        else:
            print(f"Reverse edge type missing: {reverse}")

    print("Finished degree-preserving bio graph shuffle.")
    print(f"Node types: {data.node_types}")
    print(f"Edge types: {data.edge_types}")

    return data


def prepare_graph(data, graph_mode, seed):
    """
    Prepare graph for each control mode.
    """
    if graph_mode == "bio_only":
        print("Using BIO-ONLY reaction graph.")
        data = remove_cell_line_gene_edges(data)
        return data

    if graph_mode == "bio_only_no_reaction":
        print("Using BIO-ONLY NO-REACTION graph.")
        data = remove_cell_line_gene_edges(data)
        data = remove_reaction_layer(data)
        return data

    if graph_mode == "shuffled_bio_only":
        print("Using SHUFFLED BIO-ONLY reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = shuffle_graph_edges(data, seed=seed)
        return data

    if graph_mode == "degree_shuffled_bio_only":
        print("Using DEGREE-PRESERVING SHUFFLED BIO-ONLY reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = degree_preserving_shuffle_bio_graph(data, seed=seed)
        return data

    raise ValueError(f"Unknown graph_mode: {graph_mode}")


def metric_score(metrics, select_metric):
    if select_metric == "spearman":
        return metrics["spearman"]
    if select_metric == "pearson":
        return metrics["pearson"]
    if select_metric == "rmse":
        return -metrics["rmse"]
    raise ValueError(f"Unknown select_metric: {select_metric}")


def init_lazy_model(model, data, train_batch):
    """
    Initialize Lazy modules by doing one small forward pass.
    """
    model.eval()
    with torch.no_grad():
        sample_cell = train_batch[0][:2]
        sample_gene = train_batch[1][:2]
        sample_feat = train_batch[2][:2]
        _ = model(data, sample_cell, sample_gene, sample_feat, use_graph=True)


def copy_matching_weights(source_model, target_model):
    """
    Copy every shape-compatible tensor from source to target.

    This guarantees the tabular branch is identical.
    It also copies compatible shared graph/gate parameters where possible,
    which is acceptable because we want controlled initialization.
    """
    source_state = source_model.state_dict()
    target_state = target_model.state_dict()

    copied = []
    skipped = []

    for k, v in source_state.items():
        if k in target_state and target_state[k].shape == v.shape:
            target_state[k] = v.detach().cpu().clone()
            copied.append(k)
        else:
            skipped.append(k)

    target_model.load_state_dict(target_state, strict=True)

    print(f"Copied compatible weights: {len(copied)}")
    print(f"Skipped incompatible weights: {len(skipped)}")

    return target_model


def train_residual_stage_metric(
    model,
    data,
    train_batch,
    valid_batch,
    residual_epochs=30,
    lr=3e-4,
    select_metric="spearman",
):
    """
    Train only graph residual branch and select best checkpoint by validation metric.
    """
    model.freeze_tabular()

    residual_params = (
        list(model.encoder.parameters())
        + list(model.graph_residual.parameters())
        + list(model.gate.parameters())
        + [model.residual_logit]
    )

    opt = torch.optim.AdamW(
        residual_params,
        lr=lr,
        weight_decay=1e-4,
    )

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid_metrics = None

    print(f"\nSTAGE 2: training graph residual, selecting by validation {select_metric}")

    for epoch in range(1, residual_epochs + 1):
        model.train()

        cell_idx, gene_idx, pair_feat, y = train_batch

        opt.zero_grad()
        pred = model(data, cell_idx, gene_idx, pair_feat, use_graph=True)

        mse_loss = F.mse_loss(pred, y)

        scale = 0.50 * torch.sigmoid(model.residual_logit)
        reg_loss = 0.001 * scale.pow(2)

        loss = mse_loss + reg_loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(residual_params, max_norm=1.0)
        opt.step()

        valid_metrics = evaluate_residual(model, data, valid_batch)
        score = metric_score(valid_metrics, select_metric)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_valid_metrics = valid_metrics
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"res_epoch={epoch:03d} "
            f"loss={loss.item():.4f} "
            f"valid_rmse={valid_metrics['rmse']:.4f} "
            f"valid_pearson={valid_metrics['pearson']:.4f} "
            f"valid_spearman={valid_metrics['spearman']:.4f} "
            f"res_scale={scale.item():.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"\nSelected residual epoch={best_epoch} "
        f"by validation {select_metric}. "
        f"Best valid metrics={best_valid_metrics}"
    )

    return model, best_epoch, best_valid_metrics


def run_one_mode(
    mode,
    base_model,
    raw_data,
    cfg,
    proc,
    outputs,
    split,
    seed,
    missing_mode,
    train_batch,
    valid_batch,
    test_batch,
    residual_epochs,
    select_metric,
):
    print("\n" + "=" * 100)
    print(f"MODE: {mode}")
    print("=" * 100)

    set_seed(seed)

    data = prepare_graph(raw_data, mode, seed=seed)

    if missing_mode == "no_graph_stats":
        print("Using STRICT no_graph_stats mode.")
        data = remove_gene_graph_stats(data)

    model = ResidualCMOPG(
        metadata=data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    init_lazy_model(model, data, train_batch)
    model = copy_matching_weights(base_model, model)

    # Verify tabular performance before graph residual training.
    tab_valid = evaluate_tabular(model, valid_batch[2], valid_batch[3])
    tab_test = evaluate_tabular(model, test_batch[2], test_batch[3])

    print("\nMATCHED TABULAR PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    model, selected_epoch, selected_valid_metrics = train_residual_stage_metric(
        model,
        data,
        train_batch,
        valid_batch,
        residual_epochs=residual_epochs,
        lr=3e-4,
        select_metric=select_metric,
    )

    residual_valid = evaluate_residual(model, data, valid_batch)
    residual_test = evaluate_residual(model, data, test_batch)
    residual_scale = float((0.50 * torch.sigmoid(model.residual_logit)).item())

    results = {
        "split": split,
        "seed": seed,
        "graph_mode": mode,
        "missing_mode": missing_mode,
        "select_metric": select_metric,
        "matched_tabular": True,
        "selected_epoch": selected_epoch,
        "selected_valid_metrics": selected_valid_metrics,
        "tabular_inside_model": {
            "valid": tab_valid,
            "test": tab_test,
        },
        "residual_cmopg": {
            "valid": residual_valid,
            "test": residual_test,
        },
        "residual_scale": residual_scale,
    }

    out_path = outputs / (
        f"matched_reaction_{split}_seed{seed}_{mode}_{missing_mode}_{select_metric}.json"
    )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(
        model.state_dict(),
        outputs / f"matched_reaction_model_{split}_seed{seed}_{mode}_{missing_mode}_{select_metric}.pt",
    )

    print("\nFINAL MODE RESULTS")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")

    return results


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    raw_data = torch.load(proc / "heterodata.pt", weights_only=False)

    # Use reaction bio_only graph as base metadata for tabular training.
    base_data = prepare_graph(raw_data, "bio_only", seed=args.seed)

    if args.missing_mode == "no_graph_stats":
        base_data = remove_gene_graph_stats(base_data)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(proc, cfg, args.split)

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        args.missing_mode,
    )

    print(f"Split: {args.split}")
    print(f"Seed: {args.seed}")
    print(f"Modes: {args.modes}")
    print(f"Missing mode: {args.missing_mode}")
    print(f"Select metric: {args.select_metric}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    # ------------------------------------------------------------
    # Stage 1: train tabular branch ONCE.
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print("STAGE 1: TRAINING ONE SHARED TABULAR MLP")
    print("=" * 100)

    base_model = ResidualCMOPG(
        metadata=base_data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    init_lazy_model(base_model, base_data, train_batch)

    base_model = train_tabular_stage(
        base_model,
        train_batch,
        valid_batch,
        tab_epochs=args.tab_epochs,
        lr=5e-4,
    )

    shared_tab_valid = evaluate_tabular(base_model, valid_batch[2], valid_batch[3])
    shared_tab_test = evaluate_tabular(base_model, test_batch[2], test_batch[3])

    print("\nSHARED TABULAR MODEL PERFORMANCE")
    print(json.dumps({"valid": shared_tab_valid, "test": shared_tab_test}, indent=2))

    shared_path = outputs / f"matched_shared_tabular_{args.split}_seed{args.seed}_{args.missing_mode}.pt"
    torch.save(base_model.state_dict(), shared_path)
    print(f"Saved shared tabular/base model to {shared_path}")

    # ------------------------------------------------------------
    # Stage 2: reuse same tabular for each graph mode.
    # ------------------------------------------------------------
    all_results = {}

    for mode in args.modes.split(","):
        mode = mode.strip()
        if not mode:
            continue

        all_results[mode] = run_one_mode(
            mode=mode,
            base_model=base_model,
            raw_data=raw_data,
            cfg=cfg,
            proc=proc,
            outputs=outputs,
            split=args.split,
            seed=args.seed,
            missing_mode=args.missing_mode,
            train_batch=train_batch,
            valid_batch=valid_batch,
            test_batch=test_batch,
            residual_epochs=args.residual_epochs,
            select_metric=args.select_metric,
        )

    summary_path = outputs / (
        f"matched_reaction_summary_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.json"
    )

    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved matched summary to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--modes",
        default="bio_only,bio_only_no_reaction,shuffled_bio_only",
        help="Comma-separated graph modes.",
    )
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])

    args = parser.parse_args()
    main(args)
