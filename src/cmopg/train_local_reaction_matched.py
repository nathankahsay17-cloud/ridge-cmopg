import argparse
import copy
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
    shuffle_graph_edges,
    remove_cell_line_gene_edges,
    remove_gene_graph_stats,
)
from .train_reaction_matched import (
    remove_reaction_layer,
    degree_preserving_shuffle_bio_graph,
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


def metric_score(
    m,
    select_metric,
    tabular_valid_metrics=None,
    rmse_penalty_weight=20.0,
):
    """
    Validation selection score.

    Supported:
      - spearman: select highest validation Spearman
      - pearson: select highest validation Pearson
      - rmse: select lowest validation RMSE
      - balanced: reward Pearson/Spearman but penalize RMSE damage
                  relative to the tabular validation baseline

    balanced score:
      score = Spearman + Pearson - w * max(0, RMSE - tabular_RMSE)

    Why:
      Your model improves ranking, but RMSE can get worse. This score tries
      to preserve ranking gains while avoiding epochs that damage RMSE.
    """
    if select_metric == "spearman":
        return m["spearman"]

    if select_metric == "pearson":
        return m["pearson"]

    if select_metric == "rmse":
        return -m["rmse"]

    if select_metric == "balanced":
        if tabular_valid_metrics is None:
            tabular_rmse = m["rmse"]
        else:
            tabular_rmse = tabular_valid_metrics["rmse"]

        rmse_excess = max(0.0, m["rmse"] - tabular_rmse)

        return (
            m["spearman"]
            + m["pearson"]
            - rmse_penalty_weight * rmse_excess
        )

    raise ValueError(f"Unknown select_metric: {select_metric}")




def filter_hub_reaction_pathway_edges(
    data,
    max_reaction_genes=80,
    max_reaction_pathways=25,
    max_pathway_genes=250,
    max_pathway_reactions=100,
):
    """
    Remove overly broad reaction/pathway hub edges before local features are built.

    This does NOT delete nodes. It removes edges connected to:
      - reactions with too many genes
      - reactions connected to too many pathways
      - pathways with too many genes
      - pathways with too many reactions
    """
    import copy
    import torch

    data = copy.deepcopy(data)

    bad_reactions = set()
    bad_pathways = set()

    # -----------------------------
    # Identify high-degree reactions
    # -----------------------------
    if "reaction" in data.node_types:
        num_reactions = data["reaction"].x.size(0)

        if ("gene", "participates_in_reaction", "reaction") in data.edge_types:
            ei = data["gene", "participates_in_reaction", "reaction"].edge_index
            if ei.numel() > 0:
                counts = torch.bincount(ei[1].long().cpu(), minlength=num_reactions)
                bad_reactions.update(torch.where(counts > max_reaction_genes)[0].tolist())

        if ("reaction", "belongs_to_pathway", "pathway") in data.edge_types:
            ei = data["reaction", "belongs_to_pathway", "pathway"].edge_index
            if ei.numel() > 0:
                counts = torch.bincount(ei[0].long().cpu(), minlength=num_reactions)
                bad_reactions.update(torch.where(counts > max_reaction_pathways)[0].tolist())

    # -----------------------------
    # Identify high-degree pathways
    # -----------------------------
    if "pathway" in data.node_types:
        num_pathways = data["pathway"].x.size(0)

        if ("gene", "in_pathway", "pathway") in data.edge_types:
            ei = data["gene", "in_pathway", "pathway"].edge_index
            if ei.numel() > 0:
                counts = torch.bincount(ei[1].long().cpu(), minlength=num_pathways)
                bad_pathways.update(torch.where(counts > max_pathway_genes)[0].tolist())

        if ("reaction", "belongs_to_pathway", "pathway") in data.edge_types:
            ei = data["reaction", "belongs_to_pathway", "pathway"].edge_index
            if ei.numel() > 0:
                counts = torch.bincount(ei[1].long().cpu(), minlength=num_pathways)
                bad_pathways.update(torch.where(counts > max_pathway_reactions)[0].tolist())

    print(
        "Hub filter thresholds:",
        {
            "max_reaction_genes": max_reaction_genes,
            "max_reaction_pathways": max_reaction_pathways,
            "max_pathway_genes": max_pathway_genes,
            "max_pathway_reactions": max_pathway_reactions,
        },
    )
    print(f"Hub reactions flagged: {len(bad_reactions):,}")
    print(f"Hub pathways flagged: {len(bad_pathways):,}")

    reaction_bad_mask = None
    pathway_bad_mask = None

    if "reaction" in data.node_types:
        reaction_bad_mask = torch.zeros(data["reaction"].x.size(0), dtype=torch.bool)
        if bad_reactions:
            reaction_bad_mask[torch.tensor(sorted(bad_reactions), dtype=torch.long)] = True

    if "pathway" in data.node_types:
        pathway_bad_mask = torch.zeros(data["pathway"].x.size(0), dtype=torch.bool)
        if bad_pathways:
            pathway_bad_mask[torch.tensor(sorted(bad_pathways), dtype=torch.long)] = True

    # -----------------------------
    # Remove edges touching hub nodes
    # -----------------------------
    for etype in list(data.edge_types):
        src_type, rel, dst_type = etype
        ei = data[etype].edge_index

        if ei.numel() == 0:
            continue

        keep = torch.ones(ei.size(1), dtype=torch.bool)

        if src_type == "reaction" and reaction_bad_mask is not None:
            keep &= ~reaction_bad_mask[ei[0].long().cpu()]

        if dst_type == "reaction" and reaction_bad_mask is not None:
            keep &= ~reaction_bad_mask[ei[1].long().cpu()]

        if src_type == "pathway" and pathway_bad_mask is not None:
            keep &= ~pathway_bad_mask[ei[0].long().cpu()]

        if dst_type == "pathway" and pathway_bad_mask is not None:
            keep &= ~pathway_bad_mask[ei[1].long().cpu()]

        before = ei.size(1)
        data[etype].edge_index = ei[:, keep.to(ei.device)].contiguous()
        after = data[etype].edge_index.size(1)

        if before != after:
            print(f"Hub-filtered {etype}: {before:,} -> {after:,}")

    return data


def prepare_graph(
    data,
    mode,
    seed,
    max_reaction_genes=80,
    max_reaction_pathways=25,
    max_pathway_genes=250,
    max_pathway_reactions=100,
):
    data = copy.deepcopy(data)

    if mode == "local_bio_only":
        print("Using LOCAL BIO-ONLY reaction graph.")
        data = remove_cell_line_gene_edges(data)
        return data

    if mode == "local_no_reaction":
        print("Using LOCAL NO-REACTION graph.")
        data = remove_cell_line_gene_edges(data)
        data = remove_reaction_layer(data)
        return data

    if mode == "local_shuffled":
        print("Using LOCAL SIMPLE-SHUFFLED reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = shuffle_graph_edges(data, seed=seed)
        return data

    if mode == "local_degree_shuffled":
        print("Using LOCAL DEGREE-PRESERVING SHUFFLED reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = degree_preserving_shuffle_bio_graph(data, seed=seed)
        return data


    if mode == "local_bio_filtered":
        print("Using LOCAL BIO-ONLY FILTERED reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = filter_hub_reaction_pathway_edges(
            data,
            max_reaction_genes=max_reaction_genes,
            max_reaction_pathways=max_reaction_pathways,
            max_pathway_genes=max_pathway_genes,
            max_pathway_reactions=max_pathway_reactions,
        )
        return data

    if mode == "local_no_reaction_filtered":
        print("Using LOCAL NO-REACTION FILTERED graph.")
        data = remove_cell_line_gene_edges(data)
        data = remove_reaction_layer(data)
        data = filter_hub_reaction_pathway_edges(
            data,
            max_reaction_genes=max_reaction_genes,
            max_reaction_pathways=max_reaction_pathways,
            max_pathway_genes=max_pathway_genes,
            max_pathway_reactions=max_pathway_reactions,
        )
        return data

    if mode == "local_shuffled_filtered":
        print("Using LOCAL SIMPLE-SHUFFLED FILTERED reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = filter_hub_reaction_pathway_edges(
            data,
            max_reaction_genes=max_reaction_genes,
            max_reaction_pathways=max_reaction_pathways,
            max_pathway_genes=max_pathway_genes,
            max_pathway_reactions=max_pathway_reactions,
        )
        data = shuffle_graph_edges(data, seed=seed)
        return data

    if mode == "local_degree_shuffled_filtered":
        print("Using LOCAL DEGREE-PRESERVING SHUFFLED FILTERED reaction graph.")
        data = remove_cell_line_gene_edges(data)
        data = filter_hub_reaction_pathway_edges(
            data,
            max_reaction_genes=max_reaction_genes,
            max_reaction_pathways=max_reaction_pathways,
            max_pathway_genes=max_pathway_genes,
            max_pathway_reactions=max_pathway_reactions,
        )
        data = degree_preserving_shuffle_bio_graph(data, seed=seed)
        return data

    raise ValueError(f"Unknown mode: {mode}")


def mean_neighbor_features(num_src, dst_x, edge_index):
    """
    For edge_index src -> dst, compute mean dst_x for each src.
    """
    if edge_index.numel() == 0:
        return torch.zeros((num_src, dst_x.size(1)), dtype=torch.float), torch.zeros(num_src, dtype=torch.float)

    src = edge_index[0].long()
    dst = edge_index[1].long()

    out = torch.zeros((num_src, dst_x.size(1)), dtype=torch.float)
    cnt = torch.zeros(num_src, dtype=torch.float)

    out.index_add_(0, src.cpu(), dst_x[dst.cpu()].float())
    cnt.index_add_(0, src.cpu(), torch.ones_like(src, dtype=torch.float).cpu())

    out = out / cnt.clamp_min(1.0).unsqueeze(1)
    return out, cnt


def build_local_gene_features(data):
    """
    Build one local biological-neighborhood feature vector per target gene.

    This is the key change:
      Instead of encoding the full graph globally, each target gene gets only
      summaries of its own local biological neighborhood.
    """
    gene_x = data["gene"].x.float()
    num_genes = gene_x.size(0)

    parts = []
    names = []

    # 1. Target gene features.
    parts.append(gene_x)
    names += [f"target_gene_x_{i}" for i in range(gene_x.size(1))]

    # 2. PPI local neighbor mean.
    ppi_means = torch.zeros_like(gene_x)
    ppi_counts = torch.zeros(num_genes)

    for etype in [("gene", "interacts", "gene"), ("gene", "rev_interacts", "gene")]:
        if etype in data.edge_types:
            m, c = mean_neighbor_features(num_genes, gene_x, data[etype].edge_index)
            ppi_means += m
            ppi_counts += c

    denom = (ppi_counts > 0).float().clamp_min(1.0).unsqueeze(1)
    # If both forward/reverse exist, ppi_means is approximate but useful.
    parts.append(ppi_means / denom)
    names += [f"ppi_neighbor_gene_x_mean_{i}" for i in range(gene_x.size(1))]

    # 3. Direct pathway neighborhood.
    if "pathway" in data.node_types:
        pathway_x = data["pathway"].x.float()
    else:
        pathway_x = torch.zeros((0, 1), dtype=torch.float)

    if ("gene", "in_pathway", "pathway") in data.edge_types and pathway_x.size(0) > 0:
        pathway_mean, pathway_count = mean_neighbor_features(
            num_genes,
            pathway_x,
            data["gene", "in_pathway", "pathway"].edge_index,
        )
    else:
        pathway_mean = torch.zeros((num_genes, 1), dtype=torch.float)
        pathway_count = torch.zeros(num_genes, dtype=torch.float)

    parts.append(pathway_mean)
    names += [f"direct_pathway_x_mean_{i}" for i in range(pathway_mean.size(1))]

    # 4. Reaction neighborhood.
    if "reaction" in data.node_types:
        reaction_x = data["reaction"].x.float()
    else:
        reaction_x = torch.zeros((0, 1), dtype=torch.float)

    if ("gene", "participates_in_reaction", "reaction") in data.edge_types and reaction_x.size(0) > 0:
        reaction_mean, reaction_count = mean_neighbor_features(
            num_genes,
            reaction_x,
            data["gene", "participates_in_reaction", "reaction"].edge_index,
        )
    else:
        reaction_mean = torch.zeros((num_genes, 1), dtype=torch.float)
        reaction_count = torch.zeros(num_genes, dtype=torch.float)

    parts.append(reaction_mean)
    names += [f"reaction_x_mean_{i}" for i in range(reaction_mean.size(1))]

    # 5. Reaction-connected pathway summary:
    # gene -> reaction -> pathway.
    reaction_pathway_mean = torch.zeros((num_genes, pathway_x.size(1) if pathway_x.size(0) > 0 else 1), dtype=torch.float)
    reaction_pathway_count = torch.zeros(num_genes, dtype=torch.float)

    if (
        ("gene", "participates_in_reaction", "reaction") in data.edge_types
        and ("reaction", "belongs_to_pathway", "pathway") in data.edge_types
        and pathway_x.size(0) > 0
    ):
        ge = data["gene", "participates_in_reaction", "reaction"].edge_index
        rp = data["reaction", "belongs_to_pathway", "pathway"].edge_index

        reaction_to_paths = {}
        for i in range(rp.size(1)):
            r = int(rp[0, i])
            p = int(rp[1, i])
            reaction_to_paths.setdefault(r, []).append(p)

        for i in range(ge.size(1)):
            g = int(ge[0, i])
            r = int(ge[1, i])
            for p in reaction_to_paths.get(r, []):
                reaction_pathway_mean[g] += pathway_x[p].float()
                reaction_pathway_count[g] += 1.0

        reaction_pathway_mean = reaction_pathway_mean / reaction_pathway_count.clamp_min(1.0).unsqueeze(1)

    parts.append(reaction_pathway_mean)
    names += [f"reaction_pathway_x_mean_{i}" for i in range(reaction_pathway_mean.size(1))]

    # 6. Co-reaction genes:
    # genes that participate in the same reaction as target gene.
    coreaction_gene_mean = torch.zeros_like(gene_x)
    coreaction_gene_count = torch.zeros(num_genes, dtype=torch.float)

    if ("gene", "participates_in_reaction", "reaction") in data.edge_types:
        ge = data["gene", "participates_in_reaction", "reaction"].edge_index

        reaction_to_genes = {}
        for i in range(ge.size(1)):
            g = int(ge[0, i])
            r = int(ge[1, i])
            reaction_to_genes.setdefault(r, []).append(g)

        gene_to_reactions = {}
        for i in range(ge.size(1)):
            g = int(ge[0, i])
            r = int(ge[1, i])
            gene_to_reactions.setdefault(g, []).append(r)

        for g, rs in gene_to_reactions.items():
            neighbors = set()
            for r in rs:
                neighbors.update(reaction_to_genes.get(r, []))
            neighbors.discard(g)

            if neighbors:
                idx = torch.tensor(sorted(neighbors), dtype=torch.long)
                coreaction_gene_mean[g] = gene_x[idx].mean(dim=0)
                coreaction_gene_count[g] = float(len(neighbors))

    parts.append(coreaction_gene_mean)
    names += [f"coreaction_gene_x_mean_{i}" for i in range(gene_x.size(1))]

    # 7. Count/log-degree features.
    count_feats = torch.stack([
        torch.log1p(ppi_counts),
        torch.log1p(pathway_count),
        torch.log1p(reaction_count),
        torch.log1p(reaction_pathway_count),
        torch.log1p(coreaction_gene_count),
    ], dim=1)

    parts.append(count_feats)
    names += [
        "log_ppi_degree",
        "log_direct_pathway_count",
        "log_reaction_count",
        "log_reaction_pathway_count",
        "log_coreaction_gene_count",
    ]

    local_x = torch.cat(parts, dim=1).float()
    local_x = torch.nan_to_num(local_x, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Built local gene-neighborhood features: {tuple(local_x.shape)}")
    print(f"Feature groups total dim: {len(names)}")

    return local_x




def build_local_gene_features_specific(data):
    """
    Enhanced local target-gene features.

    This wraps build_local_gene_features(data), then adds reaction-specific
    weighted features that reduce the influence of broad reaction hubs.

    No labels are used. This is safe for zero-shot gene prediction.

    Added features:
      - weighted co-reaction gene mean
      - weighted reaction-pathway mean
      - reaction specificity weight sums
      - reaction degree statistics
      - reaction-pathway degree statistics
    """
    base_x = build_local_gene_features(data)

    gene_x = data["gene"].x.float()
    num_genes = gene_x.size(0)
    gene_dim = gene_x.size(1)

    if "pathway" in data.node_types:
        pathway_x = data["pathway"].x.float()
        pathway_dim = pathway_x.size(1)
    else:
        pathway_x = torch.zeros((0, 1), dtype=torch.float)
        pathway_dim = 1

    # Fixed extra feature dimension so all modes are compatible.
    # gene_dim weighted co-reaction mean
    # pathway_dim weighted reaction-pathway mean
    # 6 scalar specificity/stat features
    extra_dim = gene_dim + pathway_dim + 6

    if (
        "reaction" not in data.node_types
        or ("gene", "participates_in_reaction", "reaction") not in data.edge_types
        or data["gene", "participates_in_reaction", "reaction"].edge_index.numel() == 0
    ):
        extra = torch.zeros((num_genes, extra_dim), dtype=torch.float)
        out = torch.cat([base_x, extra], dim=1)
        print(f"Built SPECIFIC local gene features without reactions: {tuple(out.shape)}")
        return out

    ge = data["gene", "participates_in_reaction", "reaction"].edge_index
    num_reactions = data["reaction"].x.size(0)

    # Reaction degree = number of genes in each reaction.
    reaction_gene_count = torch.bincount(
        ge[1].long().cpu(),
        minlength=num_reactions,
    ).float()

    # Specificity weight: smaller/broader reactions get higher/lower weight.
    # Broad reaction hubs are downweighted.
    reaction_specificity = 1.0 / torch.log1p(reaction_gene_count + 1.0)
    reaction_specificity = torch.nan_to_num(reaction_specificity, nan=0.0, posinf=0.0, neginf=0.0)

    # Reaction -> pathway degree.
    if ("reaction", "belongs_to_pathway", "pathway") in data.edge_types:
        rp = data["reaction", "belongs_to_pathway", "pathway"].edge_index
    else:
        rp = torch.empty((2, 0), dtype=torch.long)

    reaction_path_count = torch.zeros(num_reactions, dtype=torch.float)
    if rp.numel() > 0:
        reaction_path_count = torch.bincount(
            rp[0].long().cpu(),
            minlength=num_reactions,
        ).float()

    # Build mappings.
    reaction_to_genes = {}
    gene_to_reactions = {}

    for i in range(ge.size(1)):
        g = int(ge[0, i])
        r = int(ge[1, i])
        reaction_to_genes.setdefault(r, []).append(g)
        gene_to_reactions.setdefault(g, []).append(r)

    reaction_to_paths = {}
    if rp.numel() > 0 and pathway_x.size(0) > 0:
        for i in range(rp.size(1)):
            r = int(rp[0, i])
            pw = int(rp[1, i])
            reaction_to_paths.setdefault(r, []).append(pw)

    # Output tensors.
    weighted_coreaction_gene_mean = torch.zeros((num_genes, gene_dim), dtype=torch.float)
    weighted_reaction_pathway_mean = torch.zeros((num_genes, pathway_dim), dtype=torch.float)

    spec_weight_sum = torch.zeros(num_genes, dtype=torch.float)
    reaction_deg_mean = torch.zeros(num_genes, dtype=torch.float)
    reaction_deg_max = torch.zeros(num_genes, dtype=torch.float)
    reaction_path_deg_mean = torch.zeros(num_genes, dtype=torch.float)
    reaction_path_weight_sum = torch.zeros(num_genes, dtype=torch.float)
    specific_reaction_count = torch.zeros(num_genes, dtype=torch.float)

    # Weighted local summaries.
    for g, reactions in gene_to_reactions.items():
        weights = []
        degs = []
        path_degs = []

        for r in reactions:
            w = float(reaction_specificity[r])
            weights.append(w)
            degs.append(float(reaction_gene_count[r]))
            path_degs.append(float(reaction_path_count[r]))

            # Weighted co-reaction genes.
            genes_in_r = reaction_to_genes.get(r, [])
            neighbors = [ng for ng in genes_in_r if ng != g]

            if neighbors:
                idx = torch.tensor(neighbors, dtype=torch.long)
                weighted_coreaction_gene_mean[g] += w * gene_x[idx].mean(dim=0)

            # Weighted reaction-connected pathways.
            paths = reaction_to_paths.get(r, [])
            if paths and pathway_x.size(0) > 0:
                pidx = torch.tensor(paths, dtype=torch.long)
                weighted_reaction_pathway_mean[g] += w * pathway_x[pidx].mean(dim=0)
                reaction_path_weight_sum[g] += w

        if weights:
            wsum = float(sum(weights))
            spec_weight_sum[g] = wsum
            specific_reaction_count[g] = float(len(weights))
            reaction_deg_mean[g] = float(sum(degs) / len(degs))
            reaction_deg_max[g] = float(max(degs))
            reaction_path_deg_mean[g] = float(sum(path_degs) / len(path_degs))

            if wsum > 0:
                weighted_coreaction_gene_mean[g] /= wsum

            if reaction_path_weight_sum[g] > 0:
                weighted_reaction_pathway_mean[g] /= reaction_path_weight_sum[g]

    scalar_feats = torch.stack(
        [
            torch.log1p(spec_weight_sum),
            torch.log1p(specific_reaction_count),
            torch.log1p(reaction_deg_mean),
            torch.log1p(reaction_deg_max),
            torch.log1p(reaction_path_deg_mean),
            torch.log1p(reaction_path_weight_sum),
        ],
        dim=1,
    )

    extra = torch.cat(
        [
            weighted_coreaction_gene_mean,
            weighted_reaction_pathway_mean,
            scalar_feats,
        ],
        dim=1,
    )

    extra = torch.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)

    out = torch.cat([base_x, extra], dim=1).float()

    print(f"Built SPECIFIC local gene features: {tuple(out.shape)}")
    print(f"Added reaction-specific feature dim: {extra.size(1)}")

    return out




def build_cell_reaction_context_features(data, cell_idx, gene_idx):
    """
    Pair-level cell-line-specific reaction activity features.

    This adds biology that depends on BOTH:
      - the target gene g
      - the cell line c

    For each pair (c,g), we look at reactions containing g and estimate
    whether those reactions are active in cell line c using expression of
    the genes participating in each reaction.

    No dependency labels are used.
    """
    import torch
    import math

    n = gene_idx.numel()

    # Fixed feature dimension.
    # 0 weighted reaction activity mean
    # 1 reaction activity max
    # 2 reaction activity min
    # 3 reaction activity std
    # 4 target gene expression in this cell
    # 5 weighted activity - target expression
    # 6 log specificity weight sum
    # 7 log reaction count
    out = torch.zeros((n, 8), dtype=torch.float)

    if "cell_line" not in data.node_types:
        print("No cell_line node features found; cell reaction context = zeros.")
        return out

    if "reaction" not in data.node_types:
        print("No reaction nodes found; cell reaction context = zeros.")
        return out

    etype = ("gene", "participates_in_reaction", "reaction")
    if etype not in data.edge_types or data[etype].edge_index.numel() == 0:
        print("No gene->reaction edges found; cell reaction context = zeros.")
        return out

    cell_x = data["cell_line"].x.float().cpu()
    ge = data[etype].edge_index.long().cpu()

    num_reactions = data["reaction"].x.size(0)

    reaction_to_genes = {}
    gene_to_reactions = {}

    for i in range(ge.size(1)):
        g = int(ge[0, i])
        r = int(ge[1, i])
        reaction_to_genes.setdefault(r, []).append(g)
        gene_to_reactions.setdefault(g, []).append(r)

    reaction_gene_count = torch.bincount(
        ge[1],
        minlength=num_reactions,
    ).float()

    reaction_specificity = 1.0 / torch.log1p(reaction_gene_count + 1.0)
    reaction_specificity = torch.nan_to_num(
        reaction_specificity,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    cell_idx_cpu = cell_idx.long().cpu()
    gene_idx_cpu = gene_idx.long().cpu()

    unique_genes = torch.unique(gene_idx_cpu).tolist()

    print(f"Building cell-line-specific reaction features for {len(unique_genes):,} target genes...")

    for g in unique_genes:
        pair_pos = torch.where(gene_idx_cpu == g)[0]

        if pair_pos.numel() == 0:
            continue

        reactions = gene_to_reactions.get(int(g), [])

        if not reactions:
            # Still include target expression if available.
            if int(g) < cell_x.size(1):
                out[pair_pos, 4] = cell_x[cell_idx_cpu[pair_pos], int(g)]
            continue

        cells = cell_idx_cpu[pair_pos]

        reaction_activities = []
        weights = []

        for r in reactions:
            genes = reaction_to_genes.get(r, [])

            if not genes:
                continue

            # Keep only genes that exist as columns in cell_line.x.
            genes = [gg for gg in genes if gg < cell_x.size(1)]

            if not genes:
                continue

            w = float(reaction_specificity[r])

            if w <= 0:
                continue

            genes_t = torch.tensor(genes, dtype=torch.long)

            # activity for each pair's cell line:
            # mean expression of genes in this reaction.
            activity = cell_x[cells][:, genes_t].mean(dim=1)

            reaction_activities.append(activity)
            weights.append(w)

        if not reaction_activities:
            if int(g) < cell_x.size(1):
                out[pair_pos, 4] = cell_x[cells, int(g)]
            continue

        A = torch.stack(reaction_activities, dim=1)  # [num_pairs_for_gene, num_reactions]
        W = torch.tensor(weights, dtype=torch.float).view(1, -1)

        wsum = W.sum().clamp_min(1e-8)

        weighted_mean = (A * W).sum(dim=1) / wsum
        activity_max = A.max(dim=1).values
        activity_min = A.min(dim=1).values
        activity_std = A.std(dim=1) if A.size(1) > 1 else torch.zeros_like(weighted_mean)

        if int(g) < cell_x.size(1):
            target_expr = cell_x[cells, int(g)]
        else:
            target_expr = torch.zeros_like(weighted_mean)

        out[pair_pos, 0] = weighted_mean
        out[pair_pos, 1] = activity_max
        out[pair_pos, 2] = activity_min
        out[pair_pos, 3] = activity_std
        out[pair_pos, 4] = target_expr
        out[pair_pos, 5] = weighted_mean - target_expr
        out[pair_pos, 6] = math.log1p(float(wsum))
        out[pair_pos, 7] = math.log1p(float(len(weights)))

    out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Built cell-line-specific reaction context features: {tuple(out.shape)}")

    return out


def make_local_input_cell_specific(
    pair_feat,
    cell_idx,
    gene_idx,
    local_gene_x,
    base_pred,
    data,
):
    """
    Final input:
      pair omics features
      + target-gene local biological features
      + tabular prediction
      + cell-line-specific reaction activity features
    """
    base_x = make_local_input(pair_feat, gene_idx, local_gene_x, base_pred)
    ctx_x = build_cell_reaction_context_features(data, cell_idx, gene_idx)

    out = torch.cat([base_x.float(), ctx_x.float()], dim=1)

    print(f"Cell-specific local input shape: {tuple(out.shape)}")

    return out


class LocalResidualCorrector(nn.Module):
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


def tabular_predict(base_model, base_data, batch):
    cell_idx, gene_idx, pair_feat, y = batch

    base_model.eval()
    with torch.no_grad():
        pred = base_model(base_data, cell_idx, gene_idx, pair_feat, use_graph=False)
        pred = pred.reshape(-1).detach()

    return pred


def make_local_input(pair_feat, gene_idx, local_gene_x, base_pred):
    local = local_gene_x[gene_idx.long()]
    return torch.cat([
        pair_feat.float(),
        local.float(),
        base_pred.reshape(-1, 1).float(),
    ], dim=1)


@torch.no_grad()
def eval_local(model, x, base_pred, y):
    model.eval()
    residual, scale = model(x)
    pred = base_pred.reshape(-1) + residual.reshape(-1)
    return metrics(y.cpu().numpy(), pred.cpu().numpy()), float(scale.item())




@torch.no_grad()
def eval_local_alpha(model, x, base_pred, y, alpha=1.0):
    """
    Evaluate local residual with post-hoc shrinkage:
      prediction = tabular_prediction + alpha * learned_residual

    alpha is selected on validation only.
    """
    model.eval()
    residual, scale = model(x)
    pred = base_pred.reshape(-1) + float(alpha) * residual.reshape(-1)
    return metrics(y.cpu().numpy(), pred.cpu().numpy()), float(scale.item())


def alpha_score(m, metric):
    if metric == "spearman":
        return m["spearman"]
    if metric == "pearson":
        return m["pearson"]
    if metric == "rmse":
        return -m["rmse"]
    if metric == "balanced":
        # Simple balanced score:
        # reward ranking/correlation, penalize RMSE.
        # RMSE scale is small, so use 2.0 multiplier.
        return m["spearman"] + m["pearson"] - 2.0 * m["rmse"]
    raise ValueError(f"Unknown alpha metric: {metric}")


def select_alpha_on_validation(
    model,
    x_valid,
    base_valid,
    y_valid,
    alpha_metric="constrained_spearman_rmse",
):
    """
    Choose alpha using validation only.

    Main rule:
      Select the alpha with the best validation Spearman
      among alphas whose validation RMSE is not worse than tabular-only.

    alpha=0 means tabular-only.
    alpha=1 means full biological residual.

    This is designed to preserve ranking gains while preventing RMSE damage.
    """
    alpha_grid = [
        0.00, 0.01, 0.02, 0.03, 0.04, 0.05,
        0.08, 0.10, 0.12, 0.15, 0.18,
        0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.60, 0.70, 0.80,
        0.90, 1.00,
    ]

    # Baseline tabular metrics are exactly alpha=0.
    tab_metrics, _ = eval_local_alpha(
        model,
        x_valid,
        base_valid,
        y_valid,
        alpha=0.0,
    )
    tab_rmse = tab_metrics["rmse"]

    # Small tolerance to avoid floating-point rejection.
    rmse_tolerance = 1e-8

    rows = []

    for alpha in alpha_grid:
        m, _ = eval_local_alpha(model, x_valid, base_valid, y_valid, alpha=alpha)

        rmse_ok = m["rmse"] <= tab_rmse + rmse_tolerance

        rows.append({
            "alpha": alpha,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "pearson": m["pearson"],
            "spearman": m["spearman"],
            "rmse_ok": bool(rmse_ok),
            "tab_rmse": tab_rmse,
        })

    feasible = [r for r in rows if r["rmse_ok"]]

    # alpha=0 should always be feasible. But keep a defensive fallback.
    if not feasible:
        feasible = [rows[0]]

    # Primary objective: maximize Spearman.
    # Tie-breakers:
    #   1. higher Pearson
    #   2. lower RMSE
    #   3. larger alpha, if everything else is equal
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
    best_metrics = {
        "rmse": best["rmse"],
        "mae": best["mae"],
        "pearson": best["pearson"],
        "spearman": best["spearman"],
    }

    print("\nCONSTRAINED ALPHA CALIBRATION ON VALIDATION")
    print("-" * 115)
    print(f"Validation tabular RMSE constraint: alpha RMSE <= {tab_rmse:.6f}")
    print(f"{'alpha':<8} {'rmse':<10} {'rmse_ok':<8} {'pearson':<10} {'spearman':<10}")
    print("-" * 115)

    for r in rows:
        mark = "<-- selected" if r["alpha"] == best_alpha else ""
        ok = "yes" if r["rmse_ok"] else "no"
        print(
            f"{r['alpha']:<8.2f} "
            f"{r['rmse']:<10.6f} "
            f"{ok:<8} "
            f"{r['pearson']:<10.6f} "
            f"{r['spearman']:<10.6f} "
            f"{mark}"
        )

    return best_alpha, best_metrics, rows


def train_local_residual(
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
    select_metric="spearman",
    seed=42,
):
    set_seed(seed)

    model = LocalResidualCorrector(input_dim=x_train.size(1), hidden_dim=128, dropout=0.10)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    best_score = -float("inf")
    best_state = None
    best_epoch = None
    best_valid = None

    tabular_valid_metrics = metrics(
        y_valid.cpu().numpy(),
        base_valid.cpu().numpy(),
    )

    print("\nSTAGE 2: training LOCAL target-gene residual correction")
    print("Tabular validation metrics for balanced selection:")
    print(tabular_valid_metrics)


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

        valid_metrics, scale_value = eval_local(model, x_valid, base_valid, y_valid)
        score = metric_score(
            valid_metrics,
            select_metric,
            tabular_valid_metrics=tabular_valid_metrics,
            rmse_penalty_weight=20.0,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_valid = valid_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"local_epoch={epoch:03d} "
            f"loss={loss.item():.4f} "
            f"valid_rmse={valid_metrics['rmse']:.4f} "
            f"valid_pearson={valid_metrics['pearson']:.4f} "
            f"valid_spearman={valid_metrics['spearman']:.4f} "
            f"res_scale={scale_value:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    valid_final, scale_value = eval_local(model, x_valid, base_valid, y_valid)
    test_final, _ = eval_local(model, x_test, base_test, y_test)

    alpha_star, alpha_valid, alpha_table = select_alpha_on_validation(
        model,
        x_valid,
        base_valid,
        y_valid,
        alpha_metric="constrained_spearman_rmse",
    )

    alpha_test, _ = eval_local_alpha(
        model,
        x_test,
        base_test,
        y_test,
        alpha=alpha_star,
    )

    alpha_result = {
        "selected_alpha": alpha_star,
        "alpha_metric": "constrained_spearman_rmse",
        "alpha_valid": alpha_valid,
        "alpha_test": alpha_test,
        "alpha_table": alpha_table,
    }

    return model, best_epoch, best_valid, valid_final, test_final, scale_value, alpha_result


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    raw_data = torch.load(proc / "heterodata.pt", weights_only=False)

    # Base tabular model uses the full reaction graph metadata, but only use_graph=False predictions.
    base_data = prepare_graph(raw_data, "local_bio_only", seed=args.seed)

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
    # Stage 1: train shared tabular MLP once.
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
    # Stage 2: local residual per graph mode.
    # ------------------------------------------------------------
    all_results = {}

    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        print("\n" + "=" * 100)
        print(f"LOCAL MODE: {mode}")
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

        x_train = make_local_input_cell_specific(
            train_batch[2],
            train_batch[0],
            train_batch[1],
            local_gene_x,
            base_train,
            graph_data,
        )
        x_valid = make_local_input_cell_specific(
            valid_batch[2],
            valid_batch[0],
            valid_batch[1],
            local_gene_x,
            base_valid,
            graph_data,
        )
        x_test = make_local_input_cell_specific(
            test_batch[2],
            test_batch[0],
            test_batch[1],
            local_gene_x,
            base_test,
            graph_data,
        )

        model, best_epoch, best_valid, valid_final, test_final, scale, alpha_result = train_local_residual(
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
            select_metric=args.select_metric,
            seed=args.seed,
        )

        results = {
            "split": args.split,
            "seed": args.seed,
            "mode": mode,
            "missing_mode": args.missing_mode,
            "select_metric": args.select_metric,
            "matched_tabular": True,
            "local_target_gene_neighborhood": True,
            "selected_epoch": best_epoch,
            "selected_valid_metrics": best_valid,
            "tabular_inside_model": {
                "valid": tab_valid,
                "test": tab_test,
            },
            "local_residual_cmopg": {
                "valid": valid_final,
                "test": test_final,
            },
            "alpha_calibrated_local_residual_cmopg": {
                "valid": alpha_result["alpha_valid"],
                "test": alpha_result["alpha_test"],
            },
            "alpha_calibration": {
                "selected_alpha": alpha_result["selected_alpha"],
                "alpha_metric": alpha_result["alpha_metric"],
                "alpha_table": alpha_result["alpha_table"],
            },
            "residual_scale": scale,
            "local_feature_dim": int(x_train.size(1)),
        }

        out_path = outputs / (
            f"local_reaction_{args.split}_seed{args.seed}_{mode}_{args.missing_mode}_{args.select_metric}.json"
        )

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

        torch.save(
            model.state_dict(),
            outputs / f"local_reaction_model_{args.split}_seed{args.seed}_{mode}_{args.missing_mode}_{args.select_metric}.pt",
        )

        all_results[mode] = results

        print("\nFINAL LOCAL MODE RESULTS")
        print(json.dumps(results, indent=2))
        print(f"Saved results to {out_path}")

    summary_path = outputs / (
        f"local_reaction_summary_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.json"
    )

    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved local matched summary to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.real.yaml")
    parser.add_argument("--split", default="zero_shot_gene", choices=["random", "zero_shot_gene", "zero_shot_cell"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--modes",
        default="local_bio_only,local_no_reaction,local_shuffled,local_degree_shuffled",
    )
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--tab_epochs", type=int, default=50)
    parser.add_argument("--residual_epochs", type=int, default=30)
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse", "balanced"])
    parser.add_argument("--max_reaction_genes", type=int, default=80)
    parser.add_argument("--max_reaction_pathways", type=int, default=25)
    parser.add_argument("--max_pathway_genes", type=int, default=250)
    parser.add_argument("--max_pathway_reactions", type=int, default=100)

    args = parser.parse_args()
    main(args)
