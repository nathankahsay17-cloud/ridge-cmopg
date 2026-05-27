import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def rank_lower_is_better(values):
    # rank 1 = lowest / strongest dependency
    return pd.Series(values).rank(method="min", ascending=True).astype(int).to_numpy()

def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    k = int(args.k)

    meta = pd.read_csv(args.metadata)
    meta = meta[[args.meta_cell_col, args.lineage_col, "OncotreePrimaryDisease"]].copy()
    meta[args.meta_cell_col] = meta[args.meta_cell_col].astype(str)

    all_cases = []

    for seed in seeds:
        path = Path(f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv")
        if not path.exists():
            print("Missing:", path)
            continue

        df = pd.read_csv(path)
        df["cell_name"] = df["cell_name"].astype(str)

        df = df.merge(
            meta,
            left_on="cell_name",
            right_on=args.meta_cell_col,
            how="left",
        )

        df["lineage"] = df[args.lineage_col].fillna("UNKNOWN")
        df["primary_disease"] = df["OncotreePrimaryDisease"].fillna("UNKNOWN")

        for cell, g in df.groupby("cell_idx"):
            if len(g) < k:
                continue

            g = g.copy()

            g["true_rank"] = rank_lower_is_better(g["y_true"])
            g["tabular_rank"] = rank_lower_is_better(g["tabular_pred"])
            g["gated_pareto_rank"] = rank_lower_is_better(g["gated_fusion_pareto_pred"])
            g["gated_raw_rank"] = rank_lower_is_better(g["gated_fusion_raw_pred"])

            rescued = g[
                (g["true_rank"] <= k)
                & (g["gated_pareto_rank"] <= k)
                & (g["tabular_rank"] > k)
            ].copy()

            if rescued.empty:
                continue

            rescued["seed"] = seed
            rescued["rank_gain_vs_tabular"] = rescued["tabular_rank"] - rescued["gated_pareto_rank"]
            rescued["score_improvement_abs_error"] = rescued["tabular_abs_error"] - rescued["pareto_abs_error"]

            keep_cols = [
                "seed",
                "cell_idx",
                "cell_name",
                "lineage",
                "primary_disease",
                "gene_idx",
                "gene_name",
                "y_true",
                "tabular_pred",
                "gated_fusion_pareto_pred",
                "gated_fusion_raw_pred",
                "true_rank",
                "tabular_rank",
                "gated_pareto_rank",
                "gated_raw_rank",
                "rank_gain_vs_tabular",
                "score_improvement_abs_error",
                "gated_fusion_pareto_alpha",
                "gated_fusion_pareto_gate",
                "reaction_count",
                "pathway_count",
                "ppi_degree",
                "co_reaction_mass",
                "total_graph_coverage",
                "has_reaction",
                "has_pathway",
            ]

            all_cases.append(rescued[keep_cols])

    if not all_cases:
        raise SystemExit("No rescued cases found.")

    cases = pd.concat(all_cases, ignore_index=True)

    cases.to_csv("outputs/rescued_topk_cases_all.csv", index=False)

    # Aggregate by gene and lineage to find repeated, robust case-study candidates.
    agg = (
        cases
        .groupby(["gene_name", "lineage", "primary_disease"], dropna=False)
        .agg(
            n_rescues=("gene_name", "size"),
            n_seeds=("seed", "nunique"),
            n_cells=("cell_name", "nunique"),
            mean_true_rank=("true_rank", "mean"),
            mean_tabular_rank=("tabular_rank", "mean"),
            mean_gated_rank=("gated_pareto_rank", "mean"),
            mean_rank_gain=("rank_gain_vs_tabular", "mean"),
            mean_abs_error_gain=("score_improvement_abs_error", "mean"),
            mean_reaction_count=("reaction_count", "mean"),
            mean_pathway_count=("pathway_count", "mean"),
            mean_ppi_degree=("ppi_degree", "mean"),
            mean_total_coverage=("total_graph_coverage", "mean"),
        )
        .reset_index()
    )

    agg = agg.sort_values(
        ["n_seeds", "n_rescues", "mean_rank_gain", "mean_abs_error_gain"],
        ascending=[False, False, False, False],
    )

    agg.to_csv("outputs/rescued_topk_case_study_candidates.csv", index=False)

    print("\nRESCUED CASE-STUDY CANDIDATES")
    print("-" * 160)
    print(agg.head(args.top_n).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/rescued_topk_cases_all.csv")
    print(" - outputs/rescued_topk_case_study_candidates.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--metadata", default="data/raw/Model.csv")
    parser.add_argument("--meta_cell_col", default="ModelID")
    parser.add_argument("--lineage_col", default="OncotreeLineage")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--top_n", type=int, default=30)
    args = parser.parse_args()
    main(args)
