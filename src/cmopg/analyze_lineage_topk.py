import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy import stats
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

MODEL_COLS = {
    "tabular": "tabular_pred",
    "gated_raw": "gated_fusion_raw_pred",
    "gated_pareto": "gated_fusion_pareto_pred",
}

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

def topk_metrics(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    n = len(y_true)
    if n == 0:
        return {"precision": np.nan, "jaccard": np.nan, "ndcg": np.nan}

    k = min(int(k), n)

    # lower score = stronger dependency
    true_top = set(np.argsort(y_true)[:k])
    pred_top = set(np.argsort(pred)[:k])
    hits = len(true_top & pred_top)
    union = len(true_top | pred_top)

    rel = y_true.max() - y_true
    rel = np.maximum(rel, 0.0)

    order = np.argsort(pred)[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[order] * discounts))

    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))
    ndcg = np.nan if idcg <= 1e-12 else dcg / idcg

    return {
        "precision": hits / k,
        "jaccard": hits / union if union else np.nan,
        "ndcg": ndcg,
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
    wins = sum(x > 0 for x in diffs)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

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
        "metric": metric,
        "target": target,
        "control": control,
        "mean_difference": mean,
        "sd": sd,
        "wins": wins,
        "n": n,
        "t_p": p_t,
        "wilcoxon_p": p_w,
    }

def normalize_model_id(s):
    return str(s).strip()

def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    meta = None
    if args.metadata and Path(args.metadata).exists():
        meta = pd.read_csv(args.metadata)
        print(f"Loaded metadata: {args.metadata} | rows={len(meta):,}")
        print("Metadata columns:", meta.columns.tolist())

        if args.meta_cell_col not in meta.columns or args.lineage_col not in meta.columns:
            raise RuntimeError(
                f"Metadata must contain {args.meta_cell_col} and {args.lineage_col}."
            )

        meta[args.meta_cell_col] = meta[args.meta_cell_col].map(normalize_model_id)

    all_rows = []

    for seed in seeds:
        path = Path(f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv")
        if not path.exists():
            print("Missing:", path)
            continue

        df = pd.read_csv(path)

        if meta is not None:
            if args.pred_cell_col not in df.columns:
                raise RuntimeError(f"{path} missing prediction cell column {args.pred_cell_col}")

            df[args.pred_cell_col] = df[args.pred_cell_col].map(normalize_model_id)

            df = df.merge(
                meta[[args.meta_cell_col, args.lineage_col]],
                left_on=args.pred_cell_col,
                right_on=args.meta_cell_col,
                how="left",
            )
            df["lineage"] = df[args.lineage_col].fillna("UNKNOWN")
        else:
            # Fallback: use cell_name if present, otherwise cell_idx as pseudo-lineage.
            if "lineage" in df.columns:
                df["lineage"] = df["lineage"].fillna("UNKNOWN")
            elif "cell_lineage" in df.columns:
                df["lineage"] = df["cell_lineage"].fillna("UNKNOWN")
            else:
                raise RuntimeError(
                    "No lineage column found. Provide --metadata Model.csv or sample_info.csv with --lineage_col."
                )

        for lineage, gline in df.groupby("lineage"):
            if lineage == "UNKNOWN" or len(gline) < args.min_pairs:
                continue

            n_cells = gline["cell_idx"].nunique()
            if n_cells < args.min_cells:
                continue

            for model, pred_col in MODEL_COLS.items():
                y = gline["y_true"].to_numpy()
                p = gline[pred_col].to_numpy()

                vals = {
                    "rmse": -rmse_np(y, p),  # higher is better for tests
                    "pearson": pearson_np(y, p),
                    "spearman": spearman_np(y, p),
                }

                for metric, value in vals.items():
                    all_rows.append({
                        "seed": seed,
                        "lineage": lineage,
                        "model": model,
                        "metric": metric,
                        "value": value,
                        "raw_value": -value if metric == "rmse" else value,
                        "n_pairs": len(gline),
                        "n_cells": n_cells,
                    })

                # Cell-wise top-k within this lineage.
                cell_rows = []
                for _, gc in gline.groupby("cell_idx"):
                    if len(gc) < 2:
                        continue
                    yy = gc["y_true"].to_numpy()
                    pp = gc[pred_col].to_numpy()

                    row = {
                        "cell_spearman": spearman_np(yy, pp),
                        "cell_pearson": pearson_np(yy, pp),
                    }
                    for k in ks:
                        m = topk_metrics(yy, pp, k)
                        row[f"precision@{k}"] = m["precision"]
                        row[f"jaccard@{k}"] = m["jaccard"]
                        row[f"ndcg@{k}"] = m["ndcg"]
                    cell_rows.append(row)

                cdf = pd.DataFrame(cell_rows)
                if not cdf.empty:
                    for metric in cdf.columns:
                        all_rows.append({
                            "seed": seed,
                            "lineage": lineage,
                            "model": model,
                            "metric": metric,
                            "value": float(cdf[metric].mean()),
                            "raw_value": float(cdf[metric].mean()),
                            "n_pairs": len(gline),
                            "n_cells": n_cells,
                        })

    out = pd.DataFrame(all_rows)
    Path("outputs").mkdir(exist_ok=True)
    out.to_csv("outputs/lineage_topk_metrics.csv", index=False)

    if out.empty:
        print("No lineage rows produced.")
        return

    print("\nLINEAGE METRICS CREATED")
    print("-" * 100)
    print("Rows:", len(out))
    print("Lineages:", sorted(out["lineage"].unique())[:50])

    claims = []

    for lineage in sorted(out["lineage"].unique()):
        rows_lineage = out[out["lineage"] == lineage].to_dict("records")
        for metric in sorted(out["metric"].unique()):
            for target in ["gated_raw", "gated_pareto"]:
                res = paired_test(rows_lineage, target, "tabular", metric)
                if res:
                    res["lineage"] = lineage
                    n_cells = out[out["lineage"] == lineage]["n_cells"].mean()
                    n_pairs = out[out["lineage"] == lineage]["n_pairs"].mean()
                    res["mean_n_cells"] = n_cells
                    res["mean_n_pairs"] = n_pairs
                    claims.append(res)

    claims_df = pd.DataFrame(claims)
    claims_df.to_csv("outputs/lineage_topk_paired_tests.csv", index=False)

    print("\nTOP LINEAGE-SPECIFIC CLAIMS")
    print("-" * 130)

    if claims_df.empty:
        print("No claims.")
    else:
        show = claims_df[
            (claims_df["mean_difference"] > 0)
            & (claims_df["n"] >= args.min_seeds)
        ].copy()

        if show.empty:
            print("No positive lineage claims.")
        else:
            show = show.sort_values(["t_p", "mean_difference"], ascending=[True, False])
            cols = [
                "lineage", "target", "metric", "mean_difference",
                "wins", "n", "t_p", "wilcoxon_p",
                "mean_n_cells", "mean_n_pairs"
            ]
            print(show[cols].head(50).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/lineage_topk_metrics.csv")
    print(" - outputs/lineage_topk_paired_tests.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--ks", default="10,20,50")
    parser.add_argument("--metadata", default="")
    parser.add_argument("--pred_cell_col", default="cell_name")
    parser.add_argument("--meta_cell_col", default="ModelID")
    parser.add_argument("--lineage_col", default="OncotreeLineage")
    parser.add_argument("--min_cells", type=int, default=10)
    parser.add_argument("--min_pairs", type=int, default=5000)
    parser.add_argument("--min_seeds", type=int, default=10)
    args = parser.parse_args()
    main(args)
