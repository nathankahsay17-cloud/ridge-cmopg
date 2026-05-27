import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def find_file(path1, path2):
    p1 = Path(path1)
    if p1.exists():
        return p1
    p2 = Path(path2)
    if p2.exists():
        return p2
    return None


def stats_block(x):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return {
            "n": 0, "mean": np.nan, "std": np.nan, "median": np.nan,
            "q25": np.nan, "q75": np.nan, "min": np.nan, "max": np.nan
        }
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "median": float(x.median()),
        "q25": float(x.quantile(0.25)),
        "q75": float(x.quantile(0.75)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def add_topk_flags(df, pred_col, k):
    df = df.copy()
    df["is_true_topk"] = False
    df["is_ridge_topk"] = False
    df["is_cmopg_topk"] = False
    df["rescued_by_cmopg"] = False
    df["lost_by_cmopg"] = False

    for _, idx in df.groupby("cell_idx").groups.items():
        idx = np.asarray(list(idx))
        g = df.loc[idx]

        kk = min(k, len(g))

        true_local = set(g.index[np.argsort(g["y_true"].to_numpy())[:kk]])
        ridge_local = set(g.index[np.argsort(g["ridge_pred"].to_numpy())[:kk]])
        cmopg_local = set(g.index[np.argsort(g[pred_col].to_numpy())[:kk]])

        rescued = (true_local & cmopg_local) - ridge_local
        lost = (true_local & ridge_local) - cmopg_local

        df.loc[list(true_local), "is_true_topk"] = True
        df.loc[list(ridge_local), "is_ridge_topk"] = True
        df.loc[list(cmopg_local), "is_cmopg_topk"] = True
        if rescued:
            df.loc[list(rescued), "rescued_by_cmopg"] = True
        if lost:
            df.loc[list(lost), "lost_by_cmopg"] = True

    return df


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gate_summary_path = outdir / "gate_behavior_summary.csv"
    lineage_path = outdir / "gate_by_lineage.csv"
    coverage_path = outdir / "gate_by_coverage.csv"

    if gate_summary_path.exists() and lineage_path.exists() and not args.force:
        print("Skipping: gate analysis outputs already exist.")
        print(" -", gate_summary_path)
        print(" -", lineage_path)
        return

    summary_rows = []
    lineage_rows = []
    coverage_rows = []

    for seed in seeds:
        p = find_file(
            f"outputs/ridge_cmopg_reranker_predictions_seed{seed}_{args.split}_{args.missing_mode}_{args.lambda_metric}.csv",
            f"_PRIVATE_NOT_FOR_GITHUB/outputs/outputs/ridge_cmopg_reranker_predictions_seed{seed}_{args.split}_{args.missing_mode}_{args.lambda_metric}.csv",
        )
        if p is None:
            print("Missing Ridge-CMOPG prediction file for seed", seed)
            continue

        print("Loading", p)
        df = pd.read_csv(p)

        if "gated_pareto_gate" not in df.columns:
            raise RuntimeError(f"{p} missing gated_pareto_gate")

        df = add_topk_flags(df, args.pred_col, args.k)

        categories = {
            "all_pairs": df,
            f"true_top{args.k}": df[df["is_true_topk"]],
            f"ridge_top{args.k}": df[df["is_ridge_topk"]],
            f"cmopg_top{args.k}": df[df["is_cmopg_topk"]],
            "rescued_by_cmopg": df[df["rescued_by_cmopg"]],
            "lost_by_cmopg": df[df["lost_by_cmopg"]],
        }

        for cat, sub in categories.items():
            s = stats_block(sub["gated_pareto_gate"])
            s.update({
                "seed": seed,
                "category": cat,
                "k": args.k,
            })
            summary_rows.append(s)

        if "lineage" in df.columns:
            for lineage, g in df.groupby("lineage"):
                s = stats_block(g["gated_pareto_gate"])
                s.update({
                    "seed": seed,
                    "lineage": lineage,
                    "n_cells": int(g["cell_idx"].nunique()),
                    "n_pairs": int(len(g)),
                    "mean_lambda_used": float(g["lineage_lambda_used"].mean()) if "lineage_lambda_used" in g.columns else np.nan,
                })
                lineage_rows.append(s)

        # Optional merge with gated_fusion prediction files for reaction/pathway coverage.
        gp = find_file(
            f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv",
            f"_PRIVATE_NOT_FOR_GITHUB/outputs/outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv",
        )

        if gp is not None:
            gdf = pd.read_csv(gp)
            cov_cols = [
                c for c in [
                    "cell_name", "gene_name", "reaction_count", "pathway_count",
                    "ppi_degree", "total_graph_coverage", "has_reaction", "has_pathway"
                ]
                if c in gdf.columns
            ]

            if "cell_name" in cov_cols and "gene_name" in cov_cols:
                merged = df.merge(
                    gdf[cov_cols],
                    on=["cell_name", "gene_name"],
                    how="left",
                )

                for col in ["reaction_count", "pathway_count", "ppi_degree", "total_graph_coverage"]:
                    if col not in merged.columns:
                        continue

                    vals = merged[col].fillna(0)

                    try:
                        merged[f"{col}_bin"] = pd.qcut(vals.rank(method="first"), q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
                    except Exception:
                        merged[f"{col}_bin"] = "single_bin"

                    for b, sub in merged.groupby(f"{col}_bin"):
                        s = stats_block(sub["gated_pareto_gate"])
                        s.update({
                            "seed": seed,
                            "coverage_feature": col,
                            "bin": str(b),
                            "n_pairs": int(len(sub)),
                            "rescued_rate": float(sub["rescued_by_cmopg"].mean()) if "rescued_by_cmopg" in sub.columns else np.nan,
                        })
                        coverage_rows.append(s)

    pd.DataFrame(summary_rows).to_csv(gate_summary_path, index=False)
    pd.DataFrame(lineage_rows).to_csv(lineage_path, index=False)
    pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)

    print("\nGATE BEHAVIOR SUMMARY")
    print("-" * 120)
    sdd = pd.DataFrame(summary_rows)
    if not sdd.empty:
        agg = sdd.groupby("category").agg(
            mean_gate=("mean", "mean"),
            sd_gate=("mean", "std"),
            mean_n=("n", "mean")
        ).reset_index()
        print(agg.to_string(index=False))

    print("\nTOP LINEAGES BY MEAN GATE")
    print("-" * 120)
    ldf = pd.DataFrame(lineage_rows)
    if not ldf.empty:
        show = (
            ldf.groupby("lineage")
            .agg(
                mean_gate=("mean", "mean"),
                sd_gate=("mean", "std"),
                mean_lambda=("mean_lambda_used", "mean"),
                mean_pairs=("n_pairs", "mean"),
                mean_cells=("n_cells", "mean"),
            )
            .reset_index()
            .sort_values("mean_gate", ascending=False)
            .head(args.top_n)
        )
        print(show.to_string(index=False))

    if coverage_rows:
        print("\nCoverage gate analysis saved:", coverage_path)
    else:
        print("\nNo coverage columns available. Gate-by-coverage analysis skipped.")

    print("\nSaved:")
    print(" -", gate_summary_path)
    print(" -", lineage_path)
    print(" -", coverage_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--lambda_metric", default="ndcg@20")
    parser.add_argument("--pred_col", default="ridge_cmopg_lineage_pred")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(args)
