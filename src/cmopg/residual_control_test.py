import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy import stats
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


def ndcg_at_k(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    if len(y_true) == 0:
        return np.nan

    k = min(int(k), len(y_true))
    order = np.argsort(pred)[:k]

    rel = y_true.max() - y_true
    rel = np.maximum(rel, 0.0)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[order] * discounts))

    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))

    if idcg <= 1e-12:
        return np.nan

    return dcg / idcg


def topk_metrics(y_true, pred, k):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)

    if len(y_true) == 0:
        return {
            "precision": np.nan,
            "jaccard": np.nan,
            "ndcg": np.nan,
        }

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


def spearman_np(a, b):
    ar = pd.Series(a).rank(method="average").to_numpy()
    br = pd.Series(b).rank(method="average").to_numpy()

    if np.std(ar) == 0 or np.std(br) == 0:
        return 0.0

    return float(np.corrcoef(ar, br)[0, 1])


def pearson_np(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0

    return float(np.corrcoef(a, b)[0, 1])


def rmse_np(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def cellwise_metrics(df, pred_col, ks):
    rows = []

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
            m = topk_metrics(y, p, k)
            row[f"precision@{k}"] = m["precision"]
            row[f"jaccard@{k}"] = m["jaccard"]
            row[f"ndcg@{k}"] = m["ndcg"]

        rows.append(row)

    out = pd.DataFrame(rows)

    if out.empty:
        return {}

    return {c: float(out[c].mean()) for c in out.columns}


def all_metrics(df, pred_col, ks):
    y = df["y_true"].to_numpy()
    p = df[pred_col].to_numpy()

    out = {
        "rmse": rmse_np(y, p),
        "pearson": pearson_np(y, p),
        "spearman": spearman_np(y, p),
    }

    out.update(cellwise_metrics(df, pred_col, ks))

    return out


def make_controls(df, seed, lam_col="lineage_lambda_used"):
    rng = np.random.default_rng(seed)
    out = df.copy()

    if "bio_delta" not in out.columns:
        out["bio_delta"] = out["gated_pareto_pred"] - out["neural_tabular_pred"]

    if lam_col not in out.columns:
        out[lam_col] = 1.0

    lam = out[lam_col].to_numpy()
    delta = out["bio_delta"].to_numpy()

    # True residual
    out["ridge_cmopg_true_control"] = out["ridge_pred"] + lam * delta

    # Global shuffled residual
    shuffled = delta.copy()
    rng.shuffle(shuffled)
    out["ridge_cmopg_global_shuffle"] = out["ridge_pred"] + lam * shuffled

    # Within-cell shuffled residual
    within = np.empty_like(delta)
    for _, idx in out.groupby("cell_idx").groups.items():
        idx = np.asarray(list(idx))
        vals = delta[idx].copy()
        rng.shuffle(vals)
        within[idx] = vals

    out["ridge_cmopg_within_cell_shuffle"] = out["ridge_pred"] + lam * within

    # Random Gaussian residual matched to residual mean/std
    random_delta = rng.normal(loc=float(np.mean(delta)), scale=float(np.std(delta)), size=len(delta))
    out["ridge_cmopg_random_gaussian"] = out["ridge_pred"] + lam * random_delta

    # Sign-flipped residual
    out["ridge_cmopg_sign_flip"] = out["ridge_pred"] - lam * delta

    return out


def paired_test(rows, target, control, metric):
    t = [r for r in rows if r["model"] == target and r["metric"] == metric]
    c = [r for r in rows if r["model"] == control and r["metric"] == metric]

    tb = {r["seed"]: r["value"] for r in t}
    cb = {r["seed"]: r["value"] for r in c}

    seeds = sorted(set(tb) & set(cb))
    diffs = [tb[s] - cb[s] for s in seeds]

    if not diffs:
        return None

    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    wins = sum(d > 0 for d in diffs)

    if SCIPY_OK and len(diffs) >= 2:
        p2 = float(stats.ttest_1samp(diffs, 0.0).pvalue)
        pt = p2 / 2 if mean > 0 else 1 - p2 / 2

        try:
            pw = float(stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        except Exception:
            pw = None

        non_ties = [d for d in diffs if abs(d) > 1e-12]
        try:
            ps = float(
                stats.binomtest(
                    sum(d > 0 for d in non_ties),
                    len(non_ties),
                    p=0.5,
                    alternative="greater",
                ).pvalue
            ) if non_ties else None
        except Exception:
            ps = None
    else:
        pt = pw = ps = None

    return {
        "target": target,
        "control": control,
        "metric": metric,
        "mean_difference": mean,
        "sd": sd,
        "wins": wins,
        "n": len(diffs),
        "t_p": pt,
        "wilcoxon_p": pw,
        "sign_p": ps,
    }


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    rows = []

    model_cols = {
        "ridge": "ridge_pred",
        "true_residual": "ridge_cmopg_true_control",
        "global_shuffle": "ridge_cmopg_global_shuffle",
        "within_cell_shuffle": "ridge_cmopg_within_cell_shuffle",
        "random_gaussian": "ridge_cmopg_random_gaussian",
        "sign_flip": "ridge_cmopg_sign_flip",
    }

    for seed in seeds:
        p = Path(
            f"outputs/ridge_cmopg_reranker_predictions_seed{seed}_{args.split}_{args.missing_mode}_{args.lambda_metric}.csv"
        )

        if not p.exists():
            print("Missing:", p)
            continue

        df = pd.read_csv(p)

        df = make_controls(
            df,
            seed=seed,
            lam_col=args.lambda_column,
        )

        for model, col in model_cols.items():
            m = all_metrics(df, col, ks)

            for metric, value in m.items():
                rows.append({
                    "seed": seed,
                    "model": model,
                    "metric": metric,
                    "raw_value": value,
                    "value": -value if metric == "rmse" else value,
                })

    out = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    out.to_csv("outputs/residual_control_metric_rows.csv", index=False)

    print("\nRESIDUAL CONTROL SUMMARY")
    print("-" * 140)

    metric_order = [
        "rmse", "pearson", "spearman",
        "precision@10", "precision@20", "precision@50",
        "jaccard@10", "jaccard@20", "jaccard@50",
        "ndcg@10", "ndcg@20", "ndcg@50",
        "cell_spearman", "cell_pearson",
    ]

    for metric in metric_order:
        print(f"\n{metric}")
        for model in model_cols:
            sub = out[(out["model"] == model) & (out["metric"] == metric)]
            if sub.empty:
                continue
            vals = sub["raw_value"].to_numpy()
            print(f"{model:<24} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")

    claims = []

    controls = [
        "ridge",
        "global_shuffle",
        "within_cell_shuffle",
        "random_gaussian",
        "sign_flip",
    ]

    for metric in metric_order:
        for control in controls:
            res = paired_test(
                out.to_dict("records"),
                target="true_residual",
                control=control,
                metric=metric,
            )
            if res:
                claims.append(res)

    claims = pd.DataFrame(claims)
    claims.to_csv("outputs/residual_control_paired_tests.csv", index=False)

    print("\nTRUE RESIDUAL VS CONTROLS")
    print("-" * 140)

    show = claims[claims["mean_difference"] > 0].copy()
    if show.empty:
        print("No positive true-residual improvements.")
    else:
        show = show.sort_values(["t_p", "mean_difference"], ascending=[True, False])
        print(show.head(80).to_string(index=False))

    print("\nSaved:")
    print(" - outputs/residual_control_metric_rows.csv")
    print(" - outputs/residual_control_paired_tests.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats")
    parser.add_argument("--lambda_metric", default="ndcg@20")
    parser.add_argument("--lambda_column", default="lineage_lambda_used")
    parser.add_argument("--ks", default="10,20,50")
    args = parser.parse_args()
    main(args)
