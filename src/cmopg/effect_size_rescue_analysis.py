import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def find_prediction_file(seed, split, missing_mode, lambda_metric):
    candidates = [
        Path(f"outputs/ridge_cmopg_reranker_predictions_seed{seed}_{split}_{missing_mode}_{lambda_metric}.csv"),
        Path(f"_PRIVATE_NOT_FOR_GITHUB/outputs/outputs/ridge_cmopg_reranker_predictions_seed{seed}_{split}_{missing_mode}_{lambda_metric}.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def rank_lower_is_better(values):
    return pd.Series(values).rank(method="min", ascending=True).astype(int).to_numpy()


def analyze_cell(g, pred_col, k):
    y = g["y_true"].to_numpy()
    ridge = g["ridge_pred"].to_numpy()
    cmopg = g[pred_col].to_numpy()

    n = len(g)
    k = min(k, n)

    true_top = set(np.argsort(y)[:k])
    ridge_top = set(np.argsort(ridge)[:k])
    cmopg_top = set(np.argsort(cmopg)[:k])

    ridge_hits = len(true_top & ridge_top)
    cmopg_hits = len(true_top & cmopg_top)

    rescued_local = sorted(list((true_top & cmopg_top) - ridge_top))
    lost_local = sorted(list((true_top & ridge_top) - cmopg_top))

    return {
        "ridge_hits": ridge_hits,
        "cmopg_hits": cmopg_hits,
        "rescued_hits": len(rescued_local),
        "lost_hits": len(lost_local),
        "net_hits": cmopg_hits - ridge_hits,
        "rescued_local": rescued_local,
        "lost_local": lost_local,
    }


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary_path = outdir / "effect_size_rescue_summary.csv"
    events_path = outdir / "ridge_cmopg_rescued_events_k20.csv"

    if summary_path.exists() and events_path.exists() and not args.force:
        print("Skipping: outputs already exist.")
        print(" -", summary_path)
        print(" -", events_path)
        return

    all_summary = []
    all_events = []

    for seed in seeds:
        p = find_prediction_file(seed, args.split, args.missing_mode, args.lambda_metric)
        if p is None:
            print("Missing prediction file for seed", seed)
            continue

        print("Loading", p)
        df = pd.read_csv(p)

        required = ["cell_idx", "gene_idx", "y_true", "ridge_pred", args.pred_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise RuntimeError(f"{p} missing required columns: {missing}")

        for k in ks:
            per_cell = []

            for cell_idx, g in df.groupby("cell_idx"):
                g = g.copy()
                res = analyze_cell(g, args.pred_col, k)

                per_cell.append({
                    "seed": seed,
                    "k": k,
                    "cell_idx": cell_idx,
                    "n_genes_in_cell": len(g),
                    "ridge_hits": res["ridge_hits"],
                    "cmopg_hits": res["cmopg_hits"],
                    "rescued_hits": res["rescued_hits"],
                    "lost_hits": res["lost_hits"],
                    "net_hits": res["net_hits"],
                    "ridge_precision": res["ridge_hits"] / min(k, len(g)),
                    "cmopg_precision": res["cmopg_hits"] / min(k, len(g)),
                })

                if k == args.event_k and (res["rescued_local"] or res["lost_local"]):
                    g = g.reset_index(drop=True)
                    g["true_rank"] = rank_lower_is_better(g["y_true"])
                    g["ridge_rank"] = rank_lower_is_better(g["ridge_pred"])
                    g["cmopg_rank"] = rank_lower_is_better(g[args.pred_col])

                    for local_idx in res["rescued_local"]:
                        row = g.iloc[local_idx].to_dict()
                        row.update({
                            "seed": seed,
                            "k": k,
                            "event_type": "rescued_by_cmopg",
                            "rank_gain_vs_ridge": row["ridge_rank"] - row["cmopg_rank"],
                        })
                        all_events.append(row)

                    for local_idx in res["lost_local"]:
                        row = g.iloc[local_idx].to_dict()
                        row.update({
                            "seed": seed,
                            "k": k,
                            "event_type": "lost_by_cmopg",
                            "rank_gain_vs_ridge": row["ridge_rank"] - row["cmopg_rank"],
                        })
                        all_events.append(row)

            cdf = pd.DataFrame(per_cell)

            all_summary.append({
                "seed": seed,
                "k": k,
                "n_cells": int(cdf["cell_idx"].nunique()),
                "ridge_hits_total": int(cdf["ridge_hits"].sum()),
                "cmopg_hits_total": int(cdf["cmopg_hits"].sum()),
                "rescued_hits_total": int(cdf["rescued_hits"].sum()),
                "lost_hits_total": int(cdf["lost_hits"].sum()),
                "net_hits_total": int(cdf["net_hits"].sum()),
                "mean_rescued_per_cell": float(cdf["rescued_hits"].mean()),
                "mean_lost_per_cell": float(cdf["lost_hits"].mean()),
                "mean_net_hits_per_cell": float(cdf["net_hits"].mean()),
                "ridge_precision_mean": float(cdf["ridge_precision"].mean()),
                "cmopg_precision_mean": float(cdf["cmopg_precision"].mean()),
                "precision_gain": float(cdf["cmopg_precision"].mean() - cdf["ridge_precision"].mean()),
                "cells_improved": int((cdf["net_hits"] > 0).sum()),
                "cells_tied": int((cdf["net_hits"] == 0).sum()),
                "cells_worse": int((cdf["net_hits"] < 0).sum()),
            })

    sdf = pd.DataFrame(all_summary)
    sdf.to_csv(summary_path, index=False)

    if all_events:
        edf = pd.DataFrame(all_events)
        edf.to_csv(events_path, index=False)
    else:
        edf = pd.DataFrame()
        edf.to_csv(events_path, index=False)

    print("\nEFFECT-SIZE / RESCUE SUMMARY")
    print("-" * 120)

    for k in ks:
        sub = sdf[sdf["k"] == k]
        print(f"\nTop-{k}")
        for col in [
            "ridge_hits_total",
            "cmopg_hits_total",
            "rescued_hits_total",
            "lost_hits_total",
            "net_hits_total",
            "precision_gain",
            "cells_improved",
            "cells_worse",
        ]:
            vals = sub[col].to_numpy()
            print(f"{col:<24} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")

    if not edf.empty:
        print("\nTop rescued events by rank gain:")
        show_cols = [
            "seed", "cell_name", "lineage", "primary_disease", "gene_name",
            "true_rank", "ridge_rank", "cmopg_rank", "rank_gain_vs_ridge",
            "y_true", "ridge_pred", args.pred_col
        ]
        show_cols = [c for c in show_cols if c in edf.columns]
        print(
            edf[edf["event_type"] == "rescued_by_cmopg"]
            .sort_values(["rank_gain_vs_ridge", "true_rank"], ascending=[False, True])
            .head(args.top_n)[show_cols]
            .to_string(index=False)
        )

    print("\nSaved:")
    print(" -", summary_path)
    print(" -", events_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--lambda_metric", default="ndcg@20")
    parser.add_argument("--pred_col", default="ridge_cmopg_lineage_pred")
    parser.add_argument("--ks", default="10,20,50")
    parser.add_argument("--event_k", type=int, default=20)
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--top_n", type=int, default=30)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(args)
