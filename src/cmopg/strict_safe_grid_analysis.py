import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

SEEDS = [11,22,33,44,55,66,77,88,99,101,111,123,202,303,404,505,606,707,808,909]

ALL_METRICS = [
    "rmse", "pearson", "spearman",
    "precision@10", "precision@20", "precision@50",
    "jaccard@10", "jaccard@20", "jaccard@50",
    "ndcg@10", "ndcg@20", "ndcg@50",
    "cell_spearman", "cell_pearson",
]

RULE_METRIC_SETS = {
    "ndcg20": ["ndcg@20"],
    "p20_ndcg20": ["precision@20", "ndcg@20"],
    "p20_ndcg20_ndcg50": ["precision@20", "ndcg@20", "ndcg@50"],
    "p20_p50_ndcg20_ndcg50": ["precision@20", "precision@50", "ndcg@20", "ndcg@50"],
}

EPSILONS = [0.0, 0.0005, 0.001, 0.002, 0.005]
RMSE_TOLS = [None, 0.00025, 0.0]
LINEAGE_MIN_FRACS = [0.50, 0.60, 0.67, 0.75]


def find_json(mode, seed):
    if mode == "main":
        candidates = [
            Path(f"outputs/ridge_cmopg_reranker_seed{seed}_zero_shot_gene_no_graph_stats_ndcg@20.json"),
            Path(f"_PRIVATE_NOT_FOR_GITHUB/outputs/outputs/ridge_cmopg_reranker_seed{seed}_zero_shot_gene_no_graph_stats_ndcg@20.json"),
        ]
    elif mode == "external_24q4":
        base = Path("external_validation/depmap_24q4/outputs")
        candidates = [
            base / f"ridge_cmopg_external_seed{seed}_zero_shot_gene_no_graph_stats_ndcg@20.json",
            base / f"ridge_cmopg_reranker_seed{seed}_zero_shot_gene_no_graph_stats_ndcg@20.json",
        ]
    else:
        raise ValueError(mode)

    for p in candidates:
        if p.exists():
            return p
    return None


def signed_metric_value(metric, value):
    return -value if metric == "rmse" else value


def find_lambda_row(table, lam):
    if not isinstance(table, list) or not table:
        return None

    best = None
    best_dist = float("inf")
    for row in table:
        if "lambda" not in row:
            continue
        dist = abs(float(row["lambda"]) - float(lam))
        if dist < best_dist:
            best = row
            best_dist = dist

    return best if best_dist < 1e-9 else None


def global_allowed(result, rule_metrics, eps, rmse_tol):
    table = result.get("global_lambda_table", [])
    selected_lambda = float(result.get("global_lambda", 0.0))

    zero = find_lambda_row(table, 0.0)
    selected = find_lambda_row(table, selected_lambda)

    if zero is None or selected is None:
        return False, {"reason": "missing_global_rows"}

    checks = {}

    for metric in rule_metrics:
        if metric not in zero or metric not in selected:
            return False, {"reason": f"missing_metric_{metric}"}

        diff = signed_metric_value(metric, selected[metric]) - signed_metric_value(metric, zero[metric])
        checks[metric] = diff

        if diff < eps:
            return False, checks

    if rmse_tol is not None:
        rmse_degrade = float(selected["rmse"]) - float(zero["rmse"])
        checks["rmse_degrade"] = rmse_degrade
        if rmse_degrade > rmse_tol:
            return False, checks

    return True, checks


def lineage_allowed(result, rule_metrics, eps, rmse_tol, min_frac):
    lineage_tables = result.get("lineage_lambda_tables", {}) or {}
    lineage_lambdas = result.get("lineage_lambdas", {}) or {}

    if not lineage_tables or not lineage_lambdas:
        return False, {"reason": "missing_lineage_tables"}

    per_lineage = []

    for lineage, table in lineage_tables.items():
        selected_lambda = float(lineage_lambdas.get(lineage, result.get("default_lineage_lambda", 0.0)))

        zero = find_lambda_row(table, 0.0)
        selected = find_lambda_row(table, selected_lambda)

        if zero is None or selected is None:
            continue

        row = {"lineage": lineage, "selected_lambda": selected_lambda}
        passed_all = True

        for metric in rule_metrics:
            if metric not in zero or metric not in selected:
                passed_all = False
                row[f"{metric}_diff"] = np.nan
                continue

            diff = signed_metric_value(metric, selected[metric]) - signed_metric_value(metric, zero[metric])
            row[f"{metric}_diff"] = diff

            if diff < eps:
                passed_all = False

        if rmse_tol is not None:
            rmse_degrade = float(selected["rmse"]) - float(zero["rmse"])
            row["rmse_degrade"] = rmse_degrade
            if rmse_degrade > rmse_tol:
                passed_all = False

        row["passed_all"] = passed_all
        per_lineage.append(row)

    if not per_lineage:
        return False, {"reason": "no_valid_lineage_rows"}

    ldf = pd.DataFrame(per_lineage)

    frac_pass = float(ldf["passed_all"].mean())
    mean_diffs = {
        metric: float(ldf[f"{metric}_diff"].dropna().mean())
        for metric in rule_metrics
    }

    info = {
        "frac_pass": frac_pass,
        **{f"mean_{k}_diff": v for k, v in mean_diffs.items()},
    }

    if frac_pass < min_frac:
        return False, info

    for metric, mean_diff in mean_diffs.items():
        if mean_diff < eps:
            return False, info

    return True, info


def load_mode(mode):
    data = {}
    missing = []

    for seed in SEEDS:
        p = find_json(mode, seed)
        if p is None:
            missing.append(seed)
            continue
        data[seed] = json.loads(p.read_text())

    if missing:
        print(f"[{mode}] missing seeds:", missing)

    return data


def rows_for_rule(data, mode, variant, rule_name, rule_metrics, eps, rmse_tol, min_frac=None):
    rows = []
    decisions = []

    for seed, result in data.items():
        tm = result.get("test_metrics", {})
        ridge = tm.get("ridge", {})

        if variant == "global":
            cmopg_model = "ridge_cmopg_global"
            safe_model = "safe_global"
            allowed, info = global_allowed(result, rule_metrics, eps, rmse_tol)
        elif variant == "lineage":
            cmopg_model = "ridge_cmopg_lineage"
            safe_model = "safe_lineage"
            allowed, info = lineage_allowed(result, rule_metrics, eps, rmse_tol, min_frac=min_frac)
        else:
            raise ValueError(variant)

        cmopg = tm.get(cmopg_model, {})
        chosen = cmopg if allowed else ridge

        decisions.append({
            "mode": mode,
            "seed": seed,
            "variant": variant,
            "rule_name": rule_name,
            "eps": eps,
            "rmse_tol": rmse_tol,
            "min_frac": min_frac,
            "allowed": allowed,
            **info,
        })

        for model_name, metric_dict in [
            ("ridge", ridge),
            (cmopg_model, cmopg),
            (safe_model, chosen),
        ]:
            for metric, raw in metric_dict.items():
                rows.append({
                    "mode": mode,
                    "seed": seed,
                    "variant": variant,
                    "rule_name": rule_name,
                    "eps": eps,
                    "rmse_tol": rmse_tol,
                    "min_frac": min_frac,
                    "model": model_name,
                    "metric": metric,
                    "raw_value": raw,
                    "value": signed_metric_value(metric, raw),
                    "allowed": allowed if model_name == safe_model else None,
                })

    return rows, decisions


def paired(df, target, control, metric):
    t = df[(df["model"] == target) & (df["metric"] == metric)]
    c = df[(df["model"] == control) & (df["metric"] == metric)]

    tb = dict(zip(t["seed"], t["value"]))
    cb = dict(zip(c["seed"], c["value"]))

    common = sorted(set(tb) & set(cb))
    diffs = np.array([tb[s] - cb[s] for s in common], dtype=float)

    if len(diffs) < 2:
        return None

    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    wins = int((diffs > 0).sum())

    p2 = float(stats.ttest_1samp(diffs, 0.0).pvalue)
    t_p = p2 / 2 if mean > 0 else 1 - p2 / 2

    try:
        w_p = float(stats.wilcoxon(diffs, alternative="greater").pvalue)
    except Exception:
        w_p = None

    non_ties = [d for d in diffs if abs(d) > 1e-12]
    if non_ties:
        s_p = float(stats.binomtest(
            sum(d > 0 for d in non_ties),
            len(non_ties),
            p=0.5,
            alternative="greater",
        ).pvalue)
    else:
        s_p = None

    return {
        "mean_difference": mean,
        "sd": sd,
        "wins": wins,
        "n": len(diffs),
        "t_p": t_p,
        "wilcoxon_p": w_p,
        "sign_p": s_p,
    }


def summarize_rule(df, mode, variant, rule_name, eps, rmse_tol, min_frac):
    sub = df[
        (df["mode"] == mode)
        & (df["variant"] == variant)
        & (df["rule_name"] == rule_name)
        & (df["eps"] == eps)
    ].copy()

    if rmse_tol is None:
        sub = sub[sub["rmse_tol"].isna()]
    else:
        sub = sub[sub["rmse_tol"] == rmse_tol]

    if variant == "lineage":
        sub = sub[sub["min_frac"] == min_frac]
        safe_model = "safe_lineage"
        cmopg_model = "ridge_cmopg_lineage"
    else:
        safe_model = "safe_global"
        cmopg_model = "ridge_cmopg_global"

    out = {
        "mode": mode,
        "variant": variant,
        "rule_name": rule_name,
        "eps": eps,
        "rmse_tol": rmse_tol,
        "min_frac": min_frac,
    }

    for metric in ["precision@20", "jaccard@20", "ndcg@20", "precision@50", "ndcg@50"]:
        for model in ["ridge", cmopg_model, safe_model]:
            vals = sub[(sub["model"] == model) & (sub["metric"] == metric)]["raw_value"].to_numpy()
            if len(vals):
                out[f"{model}_{metric}_mean"] = float(vals.mean())

        r = paired(sub, safe_model, "ridge", metric)
        if r:
            out[f"safe_vs_ridge_{metric}_diff"] = r["mean_difference"]
            out[f"safe_vs_ridge_{metric}_wins"] = r["wins"]
            out[f"safe_vs_ridge_{metric}_t_p"] = r["t_p"]
            out[f"safe_vs_ridge_{metric}_wilcoxon_p"] = r["wilcoxon_p"]
            out[f"safe_vs_ridge_{metric}_sign_p"] = r["sign_p"]

        r2 = paired(sub, safe_model, cmopg_model, metric)
        if r2:
            out[f"safe_vs_cmopg_{metric}_diff"] = r2["mean_difference"]
            out[f"safe_vs_cmopg_{metric}_wins"] = r2["wins"]
            out[f"safe_vs_cmopg_{metric}_t_p"] = r2["t_p"]

    dec = sub[sub["model"].isin(["safe_global", "safe_lineage"])]
    if len(dec):
        out["allowed_count"] = int(dec.groupby("seed")["allowed"].first().sum())
        out["n_seeds"] = int(dec["seed"].nunique())

    return out


def main():
    outdir = Path("results/strict_safe_grid")
    outdir.mkdir(parents=True, exist_ok=True)

    main_data = load_mode("main")
    ext_data = load_mode("external_24q4")

    all_rows = []
    all_decisions = []

    for mode, data in [("main", main_data), ("external_24q4", ext_data)]:
        for rule_name, rule_metrics in RULE_METRIC_SETS.items():
            for eps in EPSILONS:
                for rmse_tol in RMSE_TOLS:
                    rows, decisions = rows_for_rule(
                        data=data,
                        mode=mode,
                        variant="global",
                        rule_name=rule_name,
                        rule_metrics=rule_metrics,
                        eps=eps,
                        rmse_tol=rmse_tol,
                        min_frac=None,
                    )
                    all_rows.extend(rows)
                    all_decisions.extend(decisions)

                    for min_frac in LINEAGE_MIN_FRACS:
                        rows, decisions = rows_for_rule(
                            data=data,
                            mode=mode,
                            variant="lineage",
                            rule_name=rule_name,
                            rule_metrics=rule_metrics,
                            eps=eps,
                            rmse_tol=rmse_tol,
                            min_frac=min_frac,
                        )
                        all_rows.extend(rows)
                        all_decisions.extend(decisions)

    df = pd.DataFrame(all_rows)
    dec = pd.DataFrame(all_decisions)

    df.to_csv(outdir / "strict_safe_grid_metric_rows.csv", index=False)
    dec.to_csv(outdir / "strict_safe_grid_decisions.csv", index=False)

    summary_rows = []

    # Summarize every exact rule present in decisions.
    for _, r in dec[["mode", "variant", "rule_name", "eps", "rmse_tol", "min_frac"]].drop_duplicates().iterrows():
        summary_rows.append(summarize_rule(
            df=df,
            mode=r["mode"],
            variant=r["variant"],
            rule_name=r["rule_name"],
            eps=float(r["eps"]),
            rmse_tol=None if pd.isna(r["rmse_tol"]) else float(r["rmse_tol"]),
            min_frac=None if pd.isna(r["min_frac"]) else float(r["min_frac"]),
        ))

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(outdir / "strict_safe_grid_summary.csv", index=False)

    # Join main and external to find rules that preserve main gain and avoid external harm.
    key_cols = ["variant", "rule_name", "eps", "rmse_tol", "min_frac"]

    main = sdf[sdf["mode"] == "main"].copy()
    ext = sdf[sdf["mode"] == "external_24q4"].copy()

    joined = main.merge(
        ext,
        on=key_cols,
        suffixes=("_main", "_external"),
    )

    # Practical objective:
    # preserve main precision@20 gain, and keep external harm close to zero.
    joined["objective"] = (
        joined["safe_vs_ridge_precision@20_diff_main"].fillna(-999)
        + joined["safe_vs_ridge_ndcg@20_diff_main"].fillna(-999)
        - 5.0 * np.maximum(0, -joined["safe_vs_ridge_precision@20_diff_external"].fillna(-999))
        - 5.0 * np.maximum(0, -joined["safe_vs_ridge_precision@50_diff_external"].fillna(-999))
        - 2.0 * np.maximum(0, -joined["safe_vs_ridge_ndcg@20_diff_external"].fillna(-999))
    )

    joined.to_csv(outdir / "strict_safe_grid_joined_main_external.csv", index=False)

    print("\nSTRICT SAFE GRID — TOP CANDIDATE RULES")
    print("-" * 180)

    show_cols = [
        "variant", "rule_name", "eps", "rmse_tol", "min_frac",
        "allowed_count_main", "safe_vs_ridge_precision@20_diff_main",
        "safe_vs_ridge_ndcg@20_diff_main",
        "safe_vs_ridge_precision@50_diff_main",
        "allowed_count_external", "safe_vs_ridge_precision@20_diff_external",
        "safe_vs_ridge_ndcg@20_diff_external",
        "safe_vs_ridge_precision@50_diff_external",
        "objective",
    ]

    candidate = joined.sort_values("objective", ascending=False)
    print(candidate[show_cols].head(40).to_string(index=False))

    print("\nRULES WITH EXTERNAL PRECISION@20 HARM >= -0.0005 AND MAIN PRECISION@20 GAIN > 0")
    print("-" * 180)

    filt = joined[
        (joined["safe_vs_ridge_precision@20_diff_external"] >= -0.0005)
        & (joined["safe_vs_ridge_precision@20_diff_main"] > 0)
    ].sort_values("safe_vs_ridge_precision@20_diff_main", ascending=False)

    if len(filt):
        print(filt[show_cols].head(40).to_string(index=False))
    else:
        print("No rule found that both preserves positive main precision@20 and keeps external precision@20 harm within -0.0005.")

    print("\nBEST FALLBACK RULES FOR EXTERNAL SAFETY")
    print("-" * 180)

    safest = joined.sort_values(
        ["safe_vs_ridge_precision@20_diff_external", "safe_vs_ridge_precision@50_diff_external", "safe_vs_ridge_ndcg@20_diff_external"],
        ascending=[False, False, False],
    )
    print(safest[show_cols].head(40).to_string(index=False))

    print("\nSaved:")
    print(" -", outdir / "strict_safe_grid_metric_rows.csv")
    print(" -", outdir / "strict_safe_grid_decisions.csv")
    print(" -", outdir / "strict_safe_grid_summary.csv")
    print(" -", outdir / "strict_safe_grid_joined_main_external.csv")


if __name__ == "__main__":
    main()
