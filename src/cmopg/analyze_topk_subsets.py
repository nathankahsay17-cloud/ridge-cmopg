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
    y = np.asarray(y)
    p = np.asarray(p)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def ndcg_at_k(y_true, pred, k, lower_is_stronger=True):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    n = len(y_true)
    if n == 0:
        return np.nan

    k = min(int(k), n)

    if lower_is_stronger:
        pred_order = np.argsort(pred)[:k]
        rel = y_true.max() - y_true
    else:
        pred_order = np.argsort(-pred)[:k]
        rel = y_true - y_true.min()

    rel = np.maximum(rel, 0.0)

    gains = rel[pred_order]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains * discounts))

    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))

    if idcg <= 1e-12:
        return np.nan

    return dcg / idcg


def topk_metrics(y_true, pred, k, lower_is_stronger=True):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    n = len(y_true)
    if n == 0:
        return {"precision": np.nan, "jaccard": np.nan, "ndcg": np.nan}

    k = min(int(k), n)

    if lower_is_stronger:
        true_top = set(np.argsort(y_true)[:k])
        pred_top = set(np.argsort(pred)[:k])
    else:
        true_top = set(np.argsort(-y_true)[:k])
        pred_top = set(np.argsort(-pred)[:k])

    hits = len(true_top & pred_top)
    union = len(true_top | pred_top)

    return {
        "precision": hits / k,
        "jaccard": hits / union if union else np.nan,
        "ndcg": ndcg_at_k(y_true, pred, k, lower_is_stronger),
    }


def paired_test(rows, target, control, metric):
    t = [r for r in rows if r["model"] == target and r["metric"] == metric]
    c = [r for r in rows if r["model"] == control and r["metric"] == metric]

    tb = {r["seed"]: r["value"] for r in t}
    cb = {r["seed"]: r["value"] for r in c}

    common = sorted(set(tb) & set(cb))
    diffs = [tb[s] - cb[s] for s in common]

    if not diffs:
        return None

    n = len(diffs)
    wins = sum(d > 0 for d in diffs)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    if SCIPY_OK and n >= 2:
        p_two = float(stats.ttest_1samp(diffs, 0.0).pvalue)
        p_t = p_two / 2 if mean > 0 else 1 - p_two / 2

        try:
            p_w = float(stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        except Exception:
            p_w = None

        non_ties = [d for d in diffs if abs(d) > 1e-12]
        if non_ties:
            p_s = float(
                stats.binomtest(
                    sum(d > 0 for d in non_ties),
                    len(non_ties),
                    0.5,
                    alternative="greater",
                ).pvalue
            )
        else:
            p_s = None
    else:
        p_t = None
        p_w = None
        p_s = None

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
        "sign_p": p_s,
    }


def evaluate_global(df, seed):
    rows = []

    for model, pred_col in MODEL_COLS.items():
        y = df["y_true"].to_numpy()
        p = df[pred_col].to_numpy()

        vals = {
            "rmse": rmse_np(y, p),
            "pearson": pearson_np(y, p),
            "spearman": spearman_np(y, p),
        }

        for metric, raw in vals.items():
            value = -raw if metric == "rmse" else raw
            rows.append({
                "seed": seed,
                "model": model,
                "metric": metric,
                "raw_value": raw,
                "value": value,
            })

    return rows


def evaluate_topk(df, seed, ks, lower_is_stronger):
    rows = []

    for model, pred_col in MODEL_COLS.items():
        cell_rows = []

        for _, g in df.groupby("cell_idx"):
            if len(g) < 2:
                continue

            y = g["y_true"].to_numpy()
            p = g[pred_col].to_numpy()

            row = {
                "cell_spearman": spearman_np(y, p),
                "cell_pearson": pearson_np(y, p),
            }

            for k in ks:
                m = topk_metrics(y, p, k, lower_is_stronger)
                row[f"precision@{k}"] = m["precision"]
                row[f"jaccard@{k}"] = m["jaccard"]
                row[f"ndcg@{k}"] = m["ndcg"]

            cell_rows.append(row)

        cdf = pd.DataFrame(cell_rows)

        if cdf.empty:
            continue

        for col in cdf.columns:
            rows.append({
                "seed": seed,
                "model": model,
                "metric": col,
                "raw_value": float(cdf[col].mean()),
                "value": float(cdf[col].mean()),
            })

    return rows


def evaluate_subsets(df, seed):
    rows = []

    reaction = df.get("reaction_count", pd.Series(0, index=df.index)).fillna(0)
    pathway = df.get("pathway_count", pd.Series(0, index=df.index)).fillna(0)
    coverage = df.get("total_graph_coverage", pd.Series(0, index=df.index)).fillna(0)

    reaction_pos = reaction[reaction > 0]
    pathway_pos = pathway[pathway > 0]
    coverage_pos = coverage[coverage > 0]

    reaction_q75 = reaction_pos.quantile(0.75) if len(reaction_pos) else 999999
    pathway_q75 = pathway_pos.quantile(0.75) if len(pathway_pos) else 999999
    coverage_q75 = coverage_pos.quantile(0.75) if len(coverage_pos) else 999999

    hard_q75 = df["tabular_abs_error"].quantile(0.75)
    hard_q90 = df["tabular_abs_error"].quantile(0.90)

    subsets = {
        "all": pd.Series(True, index=df.index),
        "has_reaction": reaction > 0,
        "has_pathway": pathway > 0,
        "high_reaction_q75": reaction >= reaction_q75,
        "high_pathway_q75": pathway >= pathway_q75,
        "high_total_coverage_q75": coverage >= coverage_q75,
        "hard_tabular_error_q75": df["tabular_abs_error"] >= hard_q75,
        "hard_tabular_error_q90": df["tabular_abs_error"] >= hard_q90,
    }

    for subset_name, mask in subsets.items():
        sub = df.loc[mask].copy()

        if len(sub) < 10:
            continue

        for model, pred_col in MODEL_COLS.items():
            y = sub["y_true"].to_numpy()
            p = sub[pred_col].to_numpy()

            vals = {
                "rmse": rmse_np(y, p),
                "pearson": pearson_np(y, p),
                "spearman": spearman_np(y, p),
            }

            for metric, raw in vals.items():
                value = -raw if metric == "rmse" else raw

                rows.append({
                    "seed": seed,
                    "subset": subset_name,
                    "model": model,
                    "metric": metric,
                    "raw_value": raw,
                    "value": value,
                    "n": len(sub),
                })

    return rows


def print_mean_table(title, rows, metrics):
    print(f"\n{title}")
    print("-" * 120)

    df = pd.DataFrame(rows)

    if df.empty:
        print("No rows.")
        return

    for metric in metrics:
        print(f"\n{metric}")
        for model in ["tabular", "gated_raw", "gated_pareto"]:
            sub = df[(df["model"] == model) & (df["metric"] == metric)]

            if sub.empty:
                continue

            vals = sub["raw_value"].to_numpy()
            print(f"{model:<16} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    lower_is_stronger = args.direction == "lower"

    global_rows = []
    topk_rows = []
    subset_rows = []

    print("\nCHECKING EXPORTED FILES")
    print("-" * 100)

    for seed in seeds:
        path = Path(f"outputs/gated_fusion_predictions_{args.split}_seed{seed}_{args.missing_mode}.csv")

        if not path.exists():
            print("❌ Missing:", path)
            continue

        df = pd.read_csv(path)

        print(f"✅ seed {seed}: {len(df):,} rows | {path}")

        required = [
            "y_true",
            "tabular_pred",
            "gated_fusion_raw_pred",
            "gated_fusion_pareto_pred",
            "cell_idx",
            "tabular_abs_error",
        ]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise RuntimeError(f"{path} missing columns: {missing}")

        global_rows.extend(evaluate_global(df, seed))
        topk_rows.extend(evaluate_topk(df, seed, ks, lower_is_stronger))
        subset_rows.extend(evaluate_subsets(df, seed))

    Path("outputs").mkdir(exist_ok=True)

    pd.DataFrame(global_rows).to_csv("outputs/topk_subset_global_seed_metrics.csv", index=False)
    pd.DataFrame(topk_rows).to_csv("outputs/topk_subset_cellwise_topk_seed_metrics.csv", index=False)
    pd.DataFrame(subset_rows).to_csv("outputs/topk_subset_coverage_seed_metrics.csv", index=False)

    print_mean_table(
        "GLOBAL METRICS",
        global_rows,
        ["rmse", "pearson", "spearman"],
    )

    print_mean_table(
        "CELL-WISE TOP-K METRICS",
        topk_rows,
        [f"precision@{k}" for k in ks]
        + [f"jaccard@{k}" for k in ks]
        + [f"ndcg@{k}" for k in ks]
        + ["cell_spearman", "cell_pearson"],
    )

    print("\nSUBSET METRICS")
    print("-" * 120)

    sdf = pd.DataFrame(subset_rows)

    if not sdf.empty:
        for subset in sorted(sdf["subset"].unique()):
            print(f"\nSUBSET: {subset}")
            for metric in ["rmse", "pearson", "spearman"]:
                print(f"  {metric}:")
                for model in ["tabular", "gated_raw", "gated_pareto"]:
                    sub = sdf[
                        (sdf["subset"] == subset)
                        & (sdf["model"] == model)
                        & (sdf["metric"] == metric)
                    ]

                    if sub.empty:
                        continue

                    vals = sub["raw_value"].to_numpy()
                    ns = sub["n"].to_numpy()
                    print(f"    {model:<14} {vals.mean():.6f}±{vals.std(ddof=1):.6f} mean_n={ns.mean():.0f}")

    claims = []

    for rows_name, rows_data in [
        ("global", global_rows),
        ("topk", topk_rows),
    ]:
        metrics = sorted(set(r["metric"] for r in rows_data))

        for metric in metrics:
            for target in ["gated_raw", "gated_pareto"]:
                res = paired_test(rows_data, target, "tabular", metric)
                if res:
                    res["analysis"] = rows_name
                    claims.append(res)

    if subset_rows:
        for subset in sorted(set(r["subset"] for r in subset_rows)):
            subset_data = [r for r in subset_rows if r["subset"] == subset]

            for metric in ["rmse", "pearson", "spearman"]:
                for target in ["gated_raw", "gated_pareto"]:
                    res = paired_test(subset_data, target, "tabular", metric)
                    if res:
                        res["analysis"] = f"subset:{subset}"
                        claims.append(res)

    claims_df = pd.DataFrame(claims)
    claims_df.to_csv("outputs/topk_subset_paired_tests.csv", index=False)

    print("\nTOP POTENTIAL RESCUE CLAIMS")
    print("-" * 120)

    if claims_df.empty:
        print("No claims.")
    else:
        show = claims_df[claims_df["mean_difference"] > 0].copy()

        if show.empty:
            print("No positive gated-fusion improvements found.")
        else:
            show = show.sort_values(["t_p", "mean_difference"], ascending=[True, False])
            cols = [
                "analysis",
                "target",
                "metric",
                "mean_difference",
                "wins",
                "n",
                "t_p",
                "wilcoxon_p",
                "sign_p",
            ]
            print(show[cols].head(40).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/topk_subset_global_seed_metrics.csv")
    print(" - outputs/topk_subset_cellwise_topk_seed_metrics.csv")
    print(" - outputs/topk_subset_coverage_seed_metrics.csv")
    print(" - outputs/topk_subset_paired_tests.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--ks", default="10,20,50")
    parser.add_argument("--direction", default="lower", choices=["lower", "higher"])

    main(parser.parse_args())
