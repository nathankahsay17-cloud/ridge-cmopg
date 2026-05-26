import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch

from .utils import load_config, ensure_dirs
from .train_residual_cmopg import (
    ResidualCMOPG,
    load_all_batches,
    train_tabular_stage,
    train_residual_stage,
    evaluate_tabular,
    evaluate_residual,
)


MISSING_MAP = {
    "full": [],
    "no_target_expr": [0],
    "no_mutation": [1, 4, 7],
    "no_copy_number": [2, 5, 8],
    "no_expression": [0, 3, 6],
    "no_expression_mutation": [0, 3, 6, 1, 4, 7],
    "no_expression_copy_number": [0, 3, 6, 2, 5, 8],
    "no_all_omics": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "no_graph_stats": [9, 10],
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



def remove_gene_graph_stats(data):
    """
    Remove graph-derived gene node features from data["gene"].x.

    Current gene feature layout from build_graph.py is expected to be:
      0 expression mean
      1 expression std
      2 mutation frequency
      3 copy-number mean
      4 copy-number std
      5 log STRING degree
      6 log pathway count

    This function removes columns 5 and 6 so the graph branch cannot
    use degree/pathway-count shortcuts as node features.
    """
    data = copy.deepcopy(data)

    if "gene" in data.node_types and hasattr(data["gene"], "x"):
        x = data["gene"].x
        if x is not None and x.dim() == 2 and x.size(1) >= 7:
            data["gene"].x = x[:, :5].contiguous()
            print(f"Removed graph-derived gene node features. gene.x: {tuple(x.shape)} -> {tuple(data['gene'].x.shape)}")
        else:
            print(f"Did not remove gene graph stats; unexpected gene.x shape: {None if x is None else tuple(x.shape)}")

    return data

def remove_cell_line_gene_edges(data):
    """
    Remove all graph edges involving cell_line nodes.

    Purpose:
      Tabular branch already captures cell-line omics.
      Graph branch should focus on biological topology:
        gene-gene STRING edges
        gene-pathway Reactome/MSigDB edges

    This does not modify files on disk.
    It only modifies the in-memory HeteroData object during training.
    """
    data = copy.deepcopy(data)

    removed = []
    for edge_type in list(data.edge_types):
        src, rel, dst = edge_type
        if src == "cell_line" or dst == "cell_line":
            try:
                del data[edge_type]
                removed.append(edge_type)
            except Exception as e:
                print(f"Warning: could not remove edge type {edge_type}: {e}")

    print(f"Removed cell-line edge types: {removed}")
    print(f"Remaining edge types: {data.edge_types}")

    return data



def mask_batch_features(batch, missing_mode):
    """
    Feature order:
      0 target expression
      1 target mutation
      2 target copy number
      3 cell expression mean
      4 cell mutation burden
      5 cell copy-number mean
      6 gene expression mean
      7 gene mutation frequency
      8 gene copy-number mean
      9 STRING degree
      10 pathway count
    """
    if missing_mode not in MISSING_MAP:
        raise ValueError(f"Unknown missing_mode: {missing_mode}")

    idxs = MISSING_MAP[missing_mode]
    if not idxs:
        return batch

    cell_idx, gene_idx, pair_feat, y = batch
    pair_feat = pair_feat.clone()
    pair_feat[:, idxs] = 0.0  # standardized zero = train-set mean / missing placeholder
    return cell_idx, gene_idx, pair_feat, y


def apply_missing_mode(train_batch, valid_batch, test_batch, missing_mode):
    return (
        mask_batch_features(train_batch, missing_mode),
        mask_batch_features(valid_batch, missing_mode),
        mask_batch_features(test_batch, missing_mode),
    )


def shuffle_graph_edges(data, seed):
    """
    Shuffles biological graph targets while preserving edge counts.
    This tests whether real biological topology matters.
    """
    set_seed(seed)
    data = copy.deepcopy(data)

    # Shuffle gene-gene targets.
    key = ("gene", "interacts", "gene")
    rev_key = ("gene", "rev_interacts", "gene")

    if key in data.edge_types:
        ei = data[key].edge_index
        perm = torch.randperm(ei.size(1))
        shuffled = torch.stack([ei[0], ei[1, perm]], dim=0)
        data[key].edge_index = shuffled

        if rev_key in data.edge_types:
            data[rev_key].edge_index = shuffled.flip(0)

    # Shuffle gene-pathway targets.
    gp_key = ("gene", "in_pathway", "pathway")
    pg_key = ("pathway", "has_gene", "gene")

    if gp_key in data.edge_types:
        ei = data[gp_key].edge_index
        perm = torch.randperm(ei.size(1))
        shuffled = torch.stack([ei[0], ei[1, perm]], dim=0)
        data[gp_key].edge_index = shuffled

        if pg_key in data.edge_types:
            data[pg_key].edge_index = shuffled.flip(0)

    return data



def degree_preserving_shuffle_graph_edges(data, seed=42, swaps_per_edge=10):
    """
    Degree-preserving graph randomization.

    This is stricter than simple edge shuffling.

    It preserves:
      - each gene's approximate out-degree/in-degree in gene-gene edges
      - each gene's pathway-count degree in gene-pathway edges
      - each pathway's gene-count degree in gene-pathway edges

    But it randomizes biological partners.

    Purpose:
      If real graph beats this control, the model is using meaningful
      biological topology, not just node degree or graph size.
    """
    import random
    data = copy.deepcopy(data)
    rng = random.Random(seed)

    def swap_edges(edge_index, avoid_self_loops=False):
        device = edge_index.device
        dtype = edge_index.dtype

        edges = [
            (int(edge_index[0, i]), int(edge_index[1, i]))
            for i in range(edge_index.size(1))
        ]

        if len(edges) < 2:
            return edge_index

        edge_set = set(edges)
        target_swaps = max(1, len(edges) * swaps_per_edge)
        max_attempts = target_swaps * 20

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

            # Swap targets:
            #   (a,b), (c,d) -> (a,d), (c,b)
            # This preserves source degree and target degree.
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

    # Gene-gene graph.
    gg = ("gene", "interacts", "gene")
    rev_gg = ("gene", "rev_interacts", "gene")

    if gg in data.edge_types:
        print("Degree-preserving shuffle: gene-gene edges")
        new_ei = swap_edges(data[gg].edge_index, avoid_self_loops=True)
        data[gg].edge_index = new_ei

        if rev_gg in data.edge_types:
            data[rev_gg].edge_index = new_ei.flip(0).contiguous()

    # Gene-pathway bipartite graph.
    gp = ("gene", "in_pathway", "pathway")
    pg = ("pathway", "has_gene", "gene")

    if gp in data.edge_types:
        print("Degree-preserving shuffle: gene-pathway edges")
        new_ei = swap_edges(data[gp].edge_index, avoid_self_loops=False)
        data[gp].edge_index = new_ei

        if pg in data.edge_types:
            data[pg].edge_index = new_ei.flip(0).contiguous()

    print("Finished degree-preserving graph shuffle.")
    return data

def main(
    config,
    split,
    seed,
    graph_mode,
    missing_mode,
    tab_epochs,
    residual_epochs,
):
    set_seed(seed)

    cfg = load_config(config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    data = torch.load(proc / "heterodata.pt", weights_only=False)

    if graph_mode == "shuffled":
        print("Using SHUFFLED full graph.")
        data = shuffle_graph_edges(data, seed=seed)

    elif graph_mode == "real":
        print("Using REAL full graph.")

    elif graph_mode == "bio_only":
        print("Using BIO-ONLY graph: removing cell_line → gene edges.")
        data = remove_cell_line_gene_edges(data)

    elif graph_mode == "shuffled_bio_only":
        print("Using SHUFFLED BIO-ONLY graph.")
        data = remove_cell_line_gene_edges(data)
        data = shuffle_graph_edges(data, seed=seed)

    elif graph_mode == "degree_shuffled_bio_only":
        print("Using DEGREE-PRESERVING SHUFFLED BIO-ONLY graph.")
        data = remove_cell_line_gene_edges(data)
        data = degree_preserving_shuffle_graph_edges(data, seed=seed)

    elif graph_mode == "none":
        print("Using NO graph residual. Tabular-only control.")

    else:
        raise ValueError(f"Unknown graph_mode: {graph_mode}")

    # Optional strict ablation:
    # remove STRING degree/pathway count from gene node features.
    # Pair feature columns 9 and 10 are masked later by missing_mode.
    if missing_mode == "no_graph_stats":
        print("Using STRICT no_graph_stats mode: removing degree/pathway count from tabular and gene node features.")
        data = remove_gene_graph_stats(data)

    # Reset seed AFTER graph manipulation so real/shuffled runs have
    # the same model initialization and tabular training randomness.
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

    # Initialize lazy graph parameters before state_dict saving.
    with torch.no_grad():
        sample_cell = train_batch[0][:2]
        sample_gene = train_batch[1][:2]
        sample_feat = train_batch[2][:2]
        _ = model(data, sample_cell, sample_gene, sample_feat, use_graph=True)

    # Stage 1: train tabular MLP base predictor.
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
    else:
        # Stage 2: train graph residual correction.
        model = train_residual_stage(
            model,
            data,
            train_batch,
            valid_batch,
            residual_epochs=residual_epochs,
            lr=3e-4,
        )

        residual_valid = evaluate_residual(model, data, valid_batch)
        residual_test = evaluate_residual(model, data, test_batch)
        residual_scale = float((0.25 * torch.sigmoid(model.residual_logit)).item())

    results = {
        "split": split,
        "seed": seed,
        "graph_mode": graph_mode,
        "missing_mode": missing_mode,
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
        f"residual_ablation_{split}_seed{seed}_{graph_mode}_{missing_mode}.json"
    )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    torch.save(
        model.state_dict(),
        outputs / f"residual_ablation_model_{split}_seed{seed}_{graph_mode}_{missing_mode}.pt",
    )

    print("\nFINAL RESULTS")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="random", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph_mode", default="real", choices=["real", "bio_only", "shuffled", "shuffled_bio_only", "degree_shuffled_bio_only", "none"])
    parser.add_argument("--missing_mode", default="full", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)

    args = parser.parse_args()

    main(
        config=args.config,
        split=args.split,
        seed=args.seed,
        graph_mode=args.graph_mode,
        missing_mode=args.missing_mode,
        tab_epochs=args.tab_epochs,
        residual_epochs=args.residual_epochs,
    )
