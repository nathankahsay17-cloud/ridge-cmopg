import argparse
from pathlib import Path
import pickle
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from .utils import load_config, ensure_dirs

def index_map(items):
    return {x: i for i, x in enumerate(sorted(items))}

def edge_index_from_pairs(df, src_col, dst_col, src_map, dst_map):
    src = []
    dst = []
    for _, r in df.iterrows():
        a, b = r[src_col], r[dst_col]
        if a in src_map and b in dst_map:
            src.append(src_map[a])
            dst.append(dst_map[b])
    if not src:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src, dst], dtype=torch.long)

def main(config):
    cfg = load_config(config)
    ensure_dirs(cfg)
    proc = Path(cfg["paths"]["processed_dir"])

    cell_col = cfg["columns"]["cell_line_id"]
    gene_col = cfg["columns"]["gene"]

    dep = pd.read_csv(proc / "dependency_long.csv")
    expr = pd.read_csv(proc / "expression.csv")
    gene_edges = pd.read_csv(proc / "gene_edges.csv")
    gene_pathway = pd.read_csv(proc / "gene_pathway_edges.csv")

    # Optional mechanistic Reactome event/reaction graph.
    reactome_gene_event_path = proc / "reactome_gene_event_edges.csv"
    reactome_event_pathway_path = proc / "reactome_event_pathway_edges.csv"
    use_reactome_events = (
        reactome_gene_event_path.exists()
        and reactome_event_pathway_path.exists()
    )

    if use_reactome_events:
        reactome_gene_event = pd.read_csv(reactome_gene_event_path)
        reactome_event_pathway = pd.read_csv(reactome_event_pathway_path)
        print(
            f"Using Reactome event graph: "
            f"gene-event edges={len(reactome_gene_event):,}, "
            f"event-pathway edges={len(reactome_event_pathway):,}"
        )
    else:
        reactome_gene_event = pd.DataFrame(columns=["gene", "reactome_event", "event_name"])
        reactome_event_pathway = pd.DataFrame(columns=["reactome_event", "parent_pathway", "pathway_name"])
        print("Reactome event graph not found; building old gene/pathway graph only.")


    cells = expr[cell_col].tolist()
    genes = [c for c in expr.columns if c != cell_col]
    pathways = gene_pathway["pathway"].dropna().unique().tolist()

    cell_map = index_map(cells)
    gene_map = index_map(genes)
    pathway_map = index_map(pathways)

    data = HeteroData()

    # Cell node features = baseline expression vector.
    expr_indexed = expr.set_index(cell_col).loc[sorted(cells)]
    data["cell_line"].x = torch.tensor(expr_indexed[genes].fillna(0.0).values, dtype=torch.float)

    # Gene node features must NOT use dependency labels.
    # These are safe non-label features for zero-shot/random prediction.
    import numpy as np

    mut = pd.read_csv(proc / "mutation.csv")
    cn = pd.read_csv(proc / "copy_number.csv")

    expr_gene_stats = expr[genes].replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    # Mutation/copy-number files may not contain every expression gene.
    # Missing gene columns are filled with 0.0 instead of crashing.
    mut_gene_stats = mut.reindex(columns=genes, fill_value=0.0).replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    cn_gene_stats = cn.reindex(columns=genes, fill_value=0.0).replace([float("inf"), float("-inf")], 0.0).fillna(0.0)

    degree = {g: 0 for g in genes}
    if {"gene_a", "gene_b"}.issubset(gene_edges.columns):
        for _, r in gene_edges.iterrows():
            a, b = r["gene_a"], r["gene_b"]
            if a in degree:
                degree[a] += 1
            if b in degree:
                degree[b] += 1

    pathway_count = gene_pathway.groupby("gene")["pathway"].nunique().to_dict()

    gene_stats = []
    for g in sorted(genes):
        gene_stats.append([
            float(expr_gene_stats[g].mean()),
            float(expr_gene_stats[g].std(ddof=0)),
            float(mut_gene_stats[g].mean()),
            float(cn_gene_stats[g].mean()),
            float(cn_gene_stats[g].std(ddof=0)),
            float(np.log1p(degree.get(g, 0))),
            float(np.log1p(pathway_count.get(g, 0))),
        ])

    data["gene"].x = torch.tensor(gene_stats, dtype=torch.float)

    # Pathway node features = member count.
    pathway_counts = gene_pathway.groupby("pathway")["gene"].nunique().reindex(sorted(pathways)).fillna(0)

    # Added Reactome parent pathway IDs into pathway_counts.
    # Existing pathway nodes may be MSigDB names, while Reactome event-pathway
    # edges use IDs like R-HSA-xxxx. We add those IDs as pathway nodes so
    # reaction -> pathway edges can connect.
    if use_reactome_events and "parent_pathway" in reactome_event_pathway.columns:
        reactome_parent_ids = (
            reactome_event_pathway["parent_pathway"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        missing_reactome_pathways = [
            pw for pw in reactome_parent_ids
            if pw not in set(pathway_counts.index.astype(str))
        ]

        if missing_reactome_pathways:
            add_counts = pd.Series(
                [0.0] * len(missing_reactome_pathways),
                index=missing_reactome_pathways,
                name=pathway_counts.name,
            )
            pathway_counts = pd.concat([pathway_counts, add_counts])

        print(
            f"Added Reactome parent pathway IDs into pathway_counts: "
            f"{len(missing_reactome_pathways):,} new pathway nodes"
        )

    data["pathway"].x = torch.tensor(pathway_counts.values.reshape(-1, 1), dtype=torch.float)

    # Reactome event/reaction nodes.
    if use_reactome_events:
        reaction_events = sorted(
            set(reactome_gene_event["reactome_event"].dropna().astype(str))
            | set(reactome_event_pathway["reactome_event"].dropna().astype(str))
        )
    else:
        reaction_events = []

    reaction_to_idx = {r: i for i, r in enumerate(reaction_events)}

    # Simple reaction node feature.
    # Later: add event depth, number of genes, number of pathways, evidence, etc.
    data["reaction"].x = torch.ones((len(reaction_events), 1), dtype=torch.float)

    print(f"Reaction/Event nodes: {len(reaction_events):,}")

    # ------------------------------------------------------------
    # Index mappings required by Reactome reaction/event edges.
    # Must be defined before any reaction-edge construction block.
    # ------------------------------------------------------------
    gene_to_idx = {str(g): i for i, g in enumerate(sorted(list(genes)))}

    if "pathway_counts" in locals():
        pathways = list(pathway_counts.index.astype(str))
    else:
        pathways = [str(pw) for pw in pathways]

    pathway_to_idx = {str(pw): i for i, pw in enumerate(pathways)}

    print(f"[early] gene_to_idx size: {len(gene_to_idx):,}")
    print(f"[early] pathway_to_idx size: {len(pathway_to_idx):,}")



    # cell_line -> gene edges: measured expression relationship.
    src, dst = [], []
    for c in cells:
        for g in genes:
            src.append(cell_map[c])
            dst.append(gene_map[g])
    data["cell_line", "has_expression", "gene"].edge_index = torch.tensor([src, dst], dtype=torch.long)

    # gene-gene edges.
    if {"gene_a", "gene_b"}.issubset(gene_edges.columns):
        ei = edge_index_from_pairs(gene_edges, "gene_a", "gene_b", gene_map, gene_map)
        data["gene", "interacts", "gene"].edge_index = ei
        data["gene", "rev_interacts", "gene"].edge_index = ei.flip(0)
    else:
        raise ValueError("gene_edges must have columns gene_a,gene_b for this starter code.")

    # gene-pathway edges.
    gp = edge_index_from_pairs(gene_pathway, "gene", "pathway", gene_map, pathway_map)
    data["gene", "in_pathway", "pathway"].edge_index = gp
    data["pathway", "has_gene", "gene"].edge_index = gp.flip(0)

    # Save metadata.
    metadata = {
        "cell_map": cell_map,
        "gene_map": gene_map,
        "pathway_map": pathway_map,
        "genes": sorted(genes),
        "cells": sorted(cells),
        "pathways": sorted(pathways),
    }

    
    # ------------------------------------------------------------
    # ENSURE Reactome event/reaction edges are added BEFORE saving.
    # Earlier patch may have inserted these edges after torch.save,
    # which makes the printed graph correct but heterodata.pt incomplete.
    # ------------------------------------------------------------
    if use_reactome_events and len(reaction_events) > 0:
        # Refresh pathway_to_idx after Reactome pathway merge.
        if "pathway_counts" in locals():
            pathways = list(pathway_counts.index.astype(str))
            pathway_to_idx = {str(pw): i for i, pw in enumerate(pathways)}

        if ("gene", "participates_in_reaction", "reaction") not in data.edge_types:
            ge_edges = []
            for _, r in reactome_gene_event.iterrows():
                g = str(r["gene"])
                ev = str(r["reactome_event"])

                if g in gene_to_idx and ev in reaction_to_idx:
                    ge_edges.append([gene_to_idx[g], reaction_to_idx[ev]])

            if ge_edges:
                ge_edge_index = torch.tensor(ge_edges, dtype=torch.long).t().contiguous()
            else:
                ge_edge_index = torch.empty((2, 0), dtype=torch.long)

            data["gene", "participates_in_reaction", "reaction"].edge_index = ge_edge_index
            data["reaction", "has_gene", "gene"].edge_index = ge_edge_index.flip(0).contiguous()

            print(f"[pre-save] Added gene-reaction edges: {ge_edge_index.size(1):,}")

        if ("reaction", "belongs_to_pathway", "pathway") not in data.edge_types:
            rp_edges = []
            for _, r in reactome_event_pathway.iterrows():
                ev = str(r["reactome_event"])
                pw = str(r["parent_pathway"])

                if ev in reaction_to_idx and pw in pathway_to_idx:
                    rp_edges.append([reaction_to_idx[ev], pathway_to_idx[pw]])

            if rp_edges:
                rp_edge_index = torch.tensor(rp_edges, dtype=torch.long).t().contiguous()
            else:
                rp_edge_index = torch.empty((2, 0), dtype=torch.long)

            data["reaction", "belongs_to_pathway", "pathway"].edge_index = rp_edge_index
            data["pathway", "has_reaction", "reaction"].edge_index = rp_edge_index.flip(0).contiguous()

            print(f"[pre-save] Added reaction-pathway edges: {rp_edge_index.size(1):,}")

    torch.save(data, proc / "heterodata.pt")
    with open(proc / "graph_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)



    # Force pathway_to_idx to include Reactome parent pathway IDs
    # after pathway_counts has been expanded.
    if "pathway_counts" in locals():
        pathways = list(pathway_counts.index.astype(str))
        pathway_to_idx = {str(pw): i for i, pw in enumerate(pathways)}
        print(f"Updated pathway_to_idx after Reactome merge: {len(pathway_to_idx):,}")

    # ------------------------------------------------------------
    # Safe index mappings for Reactome event/reaction edges.
    # Needed because older build_graph.py versions may not define
    # gene_to_idx/pathway_to_idx explicitly.
    # ------------------------------------------------------------
    if "gene_to_idx" not in locals():
        if "genes" not in locals():
            raise RuntimeError("Cannot create gene_to_idx because variable 'genes' does not exist.")
        gene_to_idx = {str(g): i for i, g in enumerate(sorted(list(genes)))}

    if "pathway_to_idx" not in locals():
        if "pathways" not in locals():
            raise RuntimeError("Cannot create pathway_to_idx because variable 'pathways' does not exist.")
        pathway_to_idx = {str(pw): i for i, pw in enumerate(list(pathways))}

    print(f"gene_to_idx size: {len(gene_to_idx):,}")
    print(f"pathway_to_idx size: {len(pathway_to_idx):,}")

    # ------------------------------------------------------------
    # Reactome event/reaction edges: gene <-> reaction <-> pathway
    # ------------------------------------------------------------
    if use_reactome_events and len(reaction_events) > 0:
        # gene -> reaction
        ge_edges = []
        for _, r in reactome_gene_event.iterrows():
            g = str(r["gene"])
            ev = str(r["reactome_event"])

            if g in gene_to_idx and ev in reaction_to_idx:
                ge_edges.append([gene_to_idx[g], reaction_to_idx[ev]])

        if ge_edges:
            ge_edge_index = torch.tensor(ge_edges, dtype=torch.long).t().contiguous()
        else:
            ge_edge_index = torch.empty((2, 0), dtype=torch.long)

        data["gene", "participates_in_reaction", "reaction"].edge_index = ge_edge_index
        data["reaction", "has_gene", "gene"].edge_index = ge_edge_index.flip(0).contiguous()

        # reaction -> pathway
        rp_edges = []
        for _, r in reactome_event_pathway.iterrows():
            ev = str(r["reactome_event"])
            pw = str(r["parent_pathway"])

            if ev in reaction_to_idx and pw in pathway_to_idx:
                rp_edges.append([reaction_to_idx[ev], pathway_to_idx[pw]])

        if rp_edges:
            rp_edge_index = torch.tensor(rp_edges, dtype=torch.long).t().contiguous()
        else:
            rp_edge_index = torch.empty((2, 0), dtype=torch.long)

        data["reaction", "belongs_to_pathway", "pathway"].edge_index = rp_edge_index
        data["pathway", "has_reaction", "reaction"].edge_index = rp_edge_index.flip(0).contiguous()

        print(f"Added gene-reaction edges: {ge_edge_index.size(1):,}")
        print(f"Added reaction-pathway edges: {rp_edge_index.size(1):,}")
    else:
        print("No Reactome reaction/event edges added.")


    print(data)
    print("Saved heterodata.pt and graph_metadata.pkl")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.synthetic.yaml")
    args = parser.parse_args()
    main(args.config)
