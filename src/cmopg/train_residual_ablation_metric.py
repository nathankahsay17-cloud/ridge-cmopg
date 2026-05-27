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
    degree_preserving_shuffle_graph_edges,
)


def metric_score(metrics, select_metric):
    if select_metric == "spearman":
        return metrics["spearman"]
    if select_metric == "pearson":
        return metrics["pearson"]
    if select_metric == "rmse":
        return -metrics["rmse"]
    raise ValueError(f"Unknown select_metric: {select_metric}")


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
    Train graph residual stage and select best checkpoint using validation metric.

    select_metric:
      spearman = best ranking performance
      pearson  = best linear correlation
      rmse     = best absolute error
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

    print(f"\nSTAGE 2: training graph residual correction, selecting by validation {select_metric}")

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




def remove_reaction_layer(data):
    """
    Remove Reactome reaction/event nodes and all reaction-related edges.

    This creates the no-reaction control:
      gene-gene + gene-pathway only

    Purpose:
      Test whether the Reactome reaction/event layer adds value beyond
      the older bio-only graph.
    """
    import copy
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


def prepare_graph(data, graph_mode, seed):
    if graph_mode == "real":
        print("Using REAL full graph.")
        return data

    if graph_mode == "bio_only":
        print("Using BIO-ONLY graph: removing cell_line → gene edges.")
        return remove_cell_line_gene_edges(data)

    if graph_mode == "bio_only_no_reaction":
        print("Using BIO-ONLY NO-REACTION graph: removing cell_line → gene edges and Reactome reaction layer.")
        data = remove_cell_line_gene_edges(data)
        data = remove_reaction_layer(data)
        return data

    if graph_mode == "shuffled":
        print("Using SHUFFLED full graph.")
        return shuffle_graph_edges(data, seed=seed)

    if graph_mode == "shuffled_bio_only":
        print("Using SHUFFLED BIO-ONLY graph.")
        data = remove_cell_line_gene_edges(data)
        return shuffle_graph_edges(data, seed=seed)

    if graph_mode == "degree_shuffled_bio_only":
        print("Using DEGREE-PRESERVING SHUFFLED BIO-ONLY graph.")
        data = remove_cell_line_gene_edges(data)
        return degree_preserving_shuffle_graph_edges(data, seed=seed)

    if graph_mode == "none":
        print("Using NO graph residual. Tabular-only control.")
        return data

    raise ValueError(f"Unknown graph_mode: {graph_mode}")


def main(
    config,
    split,
    seed,
    graph_mode,
    missing_mode,
    tab_epochs,
    residual_epochs,
    select_metric,
):
    set_seed(seed)

    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    data = torch.load(proc / "heterodata.pt", weights_only=False)

    data = prepare_graph(data, graph_mode, seed)

    if missing_mode == "no_graph_stats":
        print(
            "Using STRICT no_graph_stats mode: removing degree/pathway count "
            "from tabular and gene node features."
        )
        data = remove_gene_graph_stats(data)

    # Reset seed after graph manipulation, so real/shuffled runs have
    # identical tabular initialization/training randomness.
    set_seed(seed)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(proc, cfg, split)

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        missing_mode,
    )

    print(f"Split: {split}")
    print(f"Seed: {seed}")
    print(f"Graph mode: {graph_mode}")
    print(f"Missing mode: {missing_mode}")
    print(f"Residual select metric: {select_metric}")
    print(f"Train pairs: {len(train_batch[3]):,}")
    print(f"Valid pairs: {len(valid_batch[3]):,}")
    print(f"Test pairs: {len(test_batch[3]):,}")
    print(f"Pair feature dim: {train_batch[2].shape[1]}")

    model = ResidualCMOPG(
        metadata=data.metadata(),
        pair_feat_dim=train_batch[2].shape[1],
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        tab_hidden=128,
    )

    # Initialize lazy graph layers before state_dict saving.
    with torch.no_grad():
        sample_cell = train_batch[0][:2]
        sample_gene = train_batch[1][:2]
        sample_feat = train_batch[2][:2]
        _ = model(data, sample_cell, sample_gene, sample_feat, use_graph=True)

    model = train_tabular_stage(
        model,
        train_batch,
        valid_batch,
        tab_epochs=tab_epochs,
        lr=5e-4,
    )

    tab_valid = evaluate_tabular(model, valid_batch[2], valid_batch[3])
    tab_test = evaluate_tabular(model, test_batch[2], test_batch[3])

    print("\nTABULAR-ONLY PERFORMANCE")
    print(json.dumps({"valid": tab_valid, "test": tab_test}, indent=2))

    if graph_mode == "none":
        residual_valid = tab_valid
        residual_test = tab_test
        residual_scale = 0.0
        selected_epoch = None
        selected_valid_metrics = tab_valid
    else:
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
        "graph_mode": graph_mode,
        "missing_mode": missing_mode,
        "select_metric": select_metric,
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
        f"residual_metric_{split}_seed{seed}_{graph_mode}_{missing_mode}_{select_metric}.json"
    )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(
        model.state_dict(),
        outputs / f"residual_metric_model_{split}_seed{seed}_{graph_mode}_{missing_mode}_{select_metric}.pt",
    )

    print("\nFINAL RESULTS")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--graph_mode",
        default="bio_only",
        choices=["real", "bio_only", "bio_only_no_reaction", "shuffled", "shuffled_bio_only", "degree_shuffled_bio_only", "none"],
    )
    parser.add_argument("--missing_mode", default="full", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])

    args = parser.parse_args()

    main(
        config=args.config,
        split=args.split,
        seed=args.seed,
        graph_mode=args.graph_mode,
        missing_mode=args.missing_mode,
        tab_epochs=args.tab_epochs,
        residual_epochs=args.residual_epochs,
        select_metric=args.select_metric,
    )
