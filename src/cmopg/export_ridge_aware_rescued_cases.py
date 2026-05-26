import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def rank_lower_is_better(values):
    """
    Lower dependency score = stronger dependency.
    Rank 1 = strongest dependency.
    """
    return pd.Series(values).rank(method="min", ascending=True).astype(int).to_numpy()


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    k = int(args.k)

    meta_path = Path(args.metadata)
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    meta = pd.read_csv(meta_path)

    keep_meta = [args.meta_cell_col, args.lineage_col]
    if "OncotreePrimaryDisease" in meta.columns:
        keep_meta.append("OncotreePrimaryDisease")

    missing_meta = [c for c in keep_meta if c not in meta.columns]
    if missing_meta:
        raise RuntimeError(f"Metadata missing columns: {missing_meta}")

    meta = meta[keep_meta].copy()
    meta[args.meta_cell_col] = meta[args.meta_cell_col].astype(str)

    all_cases = []

    for seed in seeds:
        gated_path = Path(
            f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv"
        )

        ridge_path = Path(
            f"outputs/ridge_predictions_{args.split}_seed{seed}_{args.missing_mode}_spearman.csv"
        )

        if not gated_path.exists():
            print("Missing gated prediction file:", gated_path)
            continue

        if not ridge_path.exists():
            print("Missing ridge prediction file:", ridge_path)
            continue

        print(f"Loading seed {seed}")

        gdf = pd.read_csv(gated_path)
        rdf = pd.read_csv(ridge_path)

        required_gated = [
            "cell_name",
            "gene_name",
            "cell_idx",
            "gene_idx",
            "y_true",
            "tabular_pred",
            "gated_fusion_pareto_pred",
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

        required_ridge = [
            "cell_name",
            "gene_name",
            "ridge_pred",
        ]

        missing_gated = [c for c in required_gated if c not in gdf.columns]
        missing_ridge = [c for c in required_ridge if c not in rdf.columns]

        if missing_gated:
            raise RuntimeError(f"{gated_path} missing columns: {missing_gated}")

        if missing_ridge:
            raise RuntimeError(f"{ridge_path} missing columns: {missing_ridge}")

        gdf["cell_name"] = gdf["cell_name"].astype(str)
        gdf["gene_name"] = gdf["gene_name"].astype(str)
        rdf["cell_name"] = rdf["cell_name"].astype(str)
        rdf["gene_name"] = rdf["gene_name"].astype(str)

        df = gdf.merge(
            rdf[["cell_name", "gene_name", "ridge_pred"]],
            on=["cell_name", "gene_name"],
            how="inner",
        )

        if len(df) == 0:
            print(f"No merged rows for seed {seed}. Skipping.")
            continue

        df = df.merge(
            meta,
            left_on="cell_name",
            right_on=args.meta_cell_col,
            how="left",
        )

        df["lineage"] = df[args.lineage_col].fillna("UNKNOWN")

        if "OncotreePrimaryDisease" in df.columns:
            df["primary_disease"] = df["OncotreePrimaryDisease"].fillna("UNKNOWN")
        else:
            df["primary_disease"] = "UNKNOWN"

        for cell, g in df.groupby("cell_idx"):
            if len(g) < k:
                continue

            g = g.copy()

            g["true_rank"] = rank_lower_is_better(g["y_true"])
            g["neural_tabular_rank"] = rank_lower_is_better(g["tabular_pred"])
            g["gated_pareto_rank"] = rank_lower_is_better(g["gated_fusion_pareto_pred"])
            g["ridge_rank"] = rank_lower_is_better(g["ridge_pred"])

            rescued = g[
                (g["true_rank"] <= k)
                & (g["gated_pareto_rank"] <= k)
                & (g["neural_tabular_rank"] > k)
                & (g["ridge_rank"] > k)
            ].copy()

            if rescued.empty:
                continue

            rescued["seed"] = seed
            rescued["gain_vs_neural"] = (
                rescued["neural_tabular_rank"] - rescued["gated_pareto_rank"]
            )
            rescued["gain_vs_ridge"] = (
                rescued["ridge_rank"] - rescued["gated_pareto_rank"]
            )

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
                "ridge_pred",
                "gated_fusion_pareto_pred",
                "true_rank",
                "neural_tabular_rank",
                "ridge_rank",
                "gated_pareto_rank",
                "gain_vs_neural",
                "gain_vs_ridge",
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
        print(
            "\nNo cases found where gated_pareto rescues a true top-k dependency "
            "missed by both neural tabular and Ridge."
        )
        return

    cases = pd.concat(all_cases, ignore_index=True)

    Path("outputs").mkdir(exist_ok=True)

    cases.to_csv("outputs/ridge_aware_rescued_topk_cases_all.csv", index=False)

    agg = (
        cases
        .groupby(["gene_name", "lineage", "primary_disease"], dropna=False)
        .agg(
            n_rescues=("gene_name", "size"),
            n_seeds=("seed", "nunique"),
            n_cells=("cell_name", "nunique"),
            mean_true_rank=("true_rank", "mean"),
            mean_neural_rank=("neural_tabular_rank", "mean"),
            mean_ridge_rank=("ridge_rank", "mean"),
            mean_gated_rank=("gated_pareto_rank", "mean"),
            mean_gain_vs_neural=("gain_vs_neural", "mean"),
            mean_gain_vs_ridge=("gain_vs_ridge", "mean"),
            mean_reaction_count=("reaction_count", "mean"),
            mean_pathway_count=("pathway_count", "mean"),
            mean_ppi_degree=("ppi_degree", "mean"),
            mean_total_coverage=("total_graph_coverage", "mean"),
        )
        .reset_index()
    )

    agg = agg.sort_values(
        [
            "n_seeds",
            "n_rescues",
            "mean_gain_vs_ridge",
            "mean_total_coverage",
        ],
        ascending=[False, False, False, False],
    )

    agg.to_csv("outputs/ridge_aware_rescued_case_study_candidates.csv", index=False)

    print("\nRIDGE-AWARE RESCUED CASE-STUDY CANDIDATES")
    print("-" * 180)
    print(agg.head(args.top_n).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/ridge_aware_rescued_topk_cases_all.csv")
    print(" - outputs/ridge_aware_rescued_case_study_candidates.csv")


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
