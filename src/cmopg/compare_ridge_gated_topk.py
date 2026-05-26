import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy import stats
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


def pearson_np(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman_np(a, b):
    ar = pd.Series(a).rank(method="average").to_numpy()
    br = pd.Series(b).rank(method="average").to_numpy()
    return pearson_np(ar, br)


def rmse_np(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def ndcg_at_k(y_true, pred, k):
    # lower dependency score = stronger dependency
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    k = min(int(k), len(y_true))

    order = np.argsort(pred)[:k]
    rel = y_true.max() - y_true
    rel = np.maximum(rel, 0.0)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[order] * discounts))

    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))

    return np.nan if idcg <= 1e-12 else dcg / idcg


def topk_metrics(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    k = min(int(k), len(y_true))

    true_top = set(np.argsort(y_true)[:k])
    pred_top = set(np.argsort(pred)[:k])

    hits = len(true_top & pred_top)
    union = len(true_top | pred_top)

    return {
        "precision": hits / k,
        "jaccard": hits / union if union else np.nan,
        "ndcg": ndcg_at_k(y_true, pred, k),
    }


def paired_test(rows, target, control, metric):
    t = [r for r in rows if r["model"] == target and r["metric"] == metric]
    c = [r for r in rows if r["model"] == control and r["metric"] == metric]

    tb = {r["seed"]: r["value"] for r in t}
    cb = {r["seed"]: r["value"] for r in c}

    seeds = sorted(set(tb) & set(cb))
    diffs = [tb[s] - cb[s] for s in seeds]

    if not diffs:
        return None

    n = len(diffs)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    wins = sum(d > 0 for d in diffs)

    if SCIPY_OK and n >= 2:
        p_two = float(stats.ttest_1samp(diffs, 0.0).pvalue)
        p_t = p_two / 2 if mean > 0 else 1 - p_two / 2
        try:
            p_w = float(stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        except Exception:
            p_w = None
    else:
        p_t = None
        p_w = None

    return {
        "target": target,
        "control": control,
        "metric": metric,
        "mean_difference": mean,
        "sd": sd,
        "wins": wins,
        "n": n,
        "t_p": p_t,
        "wilcoxon_p": p_w,
    }


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    meta = None
    if args.metadata and Path(args.metadata).exists():
        meta = pd.read_csv(args.metadata)
        meta = meta[[args.meta_cell_col, args.lineage_col]].copy()
        meta[args.meta_cell_col] = meta[args.meta_cell_col].astype(str)

    global_rows = []
    topk_rows = []
    lineage_rows = []

    for seed in seeds:
        gp = Path(f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv")
        rp = Path(f"outputs/ridge_predictions_{args.split}_seed{seed}_{args.missing_mode}_spearman.csv")

        if not gp.exists() or not rp.exists():
            print("Missing seed", seed, gp.exists(), rp.exists())
            continue

        gdf = pd.read_csv(gp)
        rdf = pd.read_csv(rp)

        merged = gdf.merge(
            rdf[["cell_name", "gene_name", "ridge_pred"]],
            on=["cell_name", "gene_name"],
            how="inner",
        )

        if len(merged) == 0:
            raise RuntimeError(f"No merged rows for seed {seed}")

        if meta is not None:
            merged["cell_name"] = merged["cell_name"].astype(str)
            merged = merged.merge(
                meta,
                left_on="cell_name",
                right_on=args.meta_cell_col,
                how="left",
            )
            merged["lineage"] = merged[args.lineage_col].fillna("UNKNOWN")

        model_cols = {
            "neural_tabular": "tabular_pred",
            "gated_pareto": "gated_fusion_pareto_pred",
            "ridge": "ridge_pred",
        }

        # Global metrics
        for model, col in model_cols.items():
            y = merged["y_true"].to_numpy()
            p = merged[col].to_numpy()

            vals = {
                "rmse": -rmse_np(y, p),
                "pearson": pearson_np(y, p),
                "spearman": spearman_np(y, p),
            }

            for metric, value in vals.items():
                global_rows.append({
                    "seed": seed,
                    "model": model,
                    "metric": metric,
                    "value": value,
                    "raw_value": -value if metric == "rmse" else value,
                })

        # Cell-wise top-k
        for model, col in model_cols.items():
            cell_rows = []
            for _, gc in merged.groupby("cell_idx"):
                if len(gc) < 2:
                    continue

                y = gc["y_true"].to_numpy()
                p = gc[col].to_numpy()

                row = {
                    "cell_spearman": spearman_np(y, p),
                    "cell_pearson": pearson_np(y, p),
                }

                for k in ks:
                    m = topk_metrics(y, p, k)
                    row[f"precision@{k}"] = m["precision"]
                    row[f"jaccard@{k}"] = m["jaccard"]
                    row[f"ndcg@{k}"] = m["ndcg"]

                cell_rows.append(row)

            cdf = pd.DataFrame(cell_rows)
            for metric in cdf.columns:
                topk_rows.append({
                    "seed": seed,
                    "model": model,
                    "metric": metric,
                    "value": float(cdf[metric].mean()),
                    "raw_value": float(cdf[metric].mean()),
                })

        # Lineage top-k
        if "lineage" in merged.columns:
            for lineage, gl in merged.groupby("lineage"):
                if lineage == "UNKNOWN" or gl["cell_idx"].nunique() < args.min_cells:
                    continue

                for model, col in model_cols.items():
                    cell_rows = []
                    for _, gc in gl.groupby("cell_idx"):
                        if len(gc) < 2:
                            continue
                        y = gc["y_true"].to_numpy()
                        p = gc[col].to_numpy()

                        row = {}
                        for k in ks:
                            m = topk_metrics(y, p, k)
                            row[f"precision@{k}"] = m["precision"]
                            row[f"jaccard@{k}"] = m["jaccard"]
                            row[f"ndcg@{k}"] = m["ndcg"]
                        cell_rows.append(row)

                    cdf = pd.DataFrame(cell_rows)
                    if cdf.empty:
                        continue

                    for metric in cdf.columns:
                        lineage_rows.append({
                            "seed": seed,
                            "lineage": lineage,
                            "model": model,
                            "metric": metric,
                            "value": float(cdf[metric].mean()),
                            "raw_value": float(cdf[metric].mean()),
                            "n_cells": gl["cell_idx"].nunique(),
                            "n_pairs": len(gl),
                        })

    Path("outputs").mkdir(exist_ok=True)

    pd.DataFrame(global_rows).to_csv("outputs/ridge_vs_gated_global.csv", index=False)
    pd.DataFrame(topk_rows).to_csv("outputs/ridge_vs_gated_topk.csv", index=False)
    pd.DataFrame(lineage_rows).to_csv("outputs/ridge_vs_gated_lineage_topk.csv", index=False)

    print("\nGLOBAL SUMMARY")
    print("-" * 100)
    g = pd.DataFrame(global_rows)
    for metric in ["rmse", "pearson", "spearman"]:
        print("\n", metric)
        for model in ["neural_tabular", "gated_pareto", "ridge"]:
            sub = g[(g["model"] == model) & (g["metric"] == metric)]
            vals = sub["raw_value"].to_numpy()
            print(f"{model:<16} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")

    print("\nTOP-K SUMMARY")
    print("-" * 100)
    t = pd.DataFrame(topk_rows)
    for metric in [f"precision@{k}" for k in ks] + [f"jaccard@{k}" for k in ks] + [f"ndcg@{k}" for k in ks]:
        print("\n", metric)
        for model in ["neural_tabular", "gated_pareto", "ridge"]:
            sub = t[(t["model"] == model) & (t["metric"] == metric)]
            vals = sub["raw_value"].to_numpy()
            print(f"{model:<16} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")

    claims = []
    for rows_name, rows_data in [("global", global_rows), ("topk", topk_rows)]:
        metrics = sorted(set(r["metric"] for r in rows_data))
        for metric in metrics:
            for target in ["gated_pareto", "ridge"]:
                res = paired_test(rows_data, target, "neural_tabular", metric)
                if res:
                    res["analysis"] = rows_name
                    claims.append(res)

            res = paired_test(rows_data, "gated_pareto", "ridge", metric)
            if res:
                res["analysis"] = rows_name
                claims.append(res)

    if lineage_rows:
        for lineage in sorted(set(r["lineage"] for r in lineage_rows)):
            rows_l = [r for r in lineage_rows if r["lineage"] == lineage]
            metrics = sorted(set(r["metric"] for r in rows_l))
            for metric in metrics:
                res = paired_test(rows_l, "gated_pareto", "ridge", metric)
                if res:
                    res["analysis"] = f"lineage:{lineage}"
                    claims.append(res)

    claims_df = pd.DataFrame(claims)
    claims_df.to_csv("outputs/ridge_vs_gated_paired_tests.csv", index=False)

    print("\nBEST CLAIMS")
    print("-" * 120)
    show = claims_df[claims_df["mean_difference"] > 0].copy()
    if show.empty:
        print("No positive claims.")
    else:
        show = show.sort_values(["t_p", "mean_difference"], ascending=[True, False])
        print(show.head(50).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/ridge_vs_gated_global.csv")
    print(" - outputs/ridge_vs_gated_topk.csv")
    print(" - outputs/ridge_vs_gated_lineage_topk.csv")
    print(" - outputs/ridge_vs_gated_paired_tests.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--ks", default="10,20,50")
    parser.add_argument("--metadata", default="data/raw/Model.csv")
    parser.add_argument("--meta_cell_col", default="ModelID")
    parser.add_argument("--lineage_col", default="OncotreeLineage")
    parser.add_argument("--min_cells", type=int, default=10)
    args = parser.parse_args()
    main(args)
