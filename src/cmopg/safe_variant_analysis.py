import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats


METRICS = [
    "rmse", "pearson", "spearman",
    "precision@10", "precision@20", "precision@50",
    "jaccard@10", "jaccard@20", "jaccard@50",
    "ndcg@10", "ndcg@20", "ndcg@50",
    "cell_spearman", "cell_pearson",
]


def metric_value(metrics, metric):
    if metric not in metrics:
        return None
    v = metrics[metric]
    return -v if metric == "rmse" else v


def paired_test(df, target, control, metric):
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
        "target": target,
        "control": control,
        "metric": metric,
        "mean_difference": mean,
        "sd": sd,
        "wins": wins,
        "n": len(diffs),
        "t_p": t_p,
        "wilcoxon_p": w_p,
        "sign_p": s_p,
    }


def find_json(seed, mode):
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
        raise ValueError(f"Unknown mode: {mode}")

    for p in candidates:
        if p.exists():
            return p

    return None


def extract_validation_decision(result, variant, select_metric, min_gain):
    """
    Returns True if the variant should be allowed, based only on validation-side
    information stored in the result JSON.

    Safe fallback logic:
    1. Prefer explicit validation/lambda tables if available.
    2. If unavailable, use selected lambda > 0 as the weakest validation-only signal,
       because lambda was selected on validation.
    """
    ridge_val = None
    variant_best_val = None
    selected_lambda = None

    # Common keys from our reranker outputs.
    if variant == "global":
        selected_lambda = result.get("global_lambda", None)

        candidate_table_keys = [
            "global_lambda_table",
            "lambda_table",
            "global_selection_table",
            "global_lambda_tables",
        ]

    elif variant == "lineage":
        # Lineage has many lambdas. Treat as allowed if any nonzero lineage lambda exists.
        lineage_lambdas = result.get("lineage_lambdas", {}) or {}
        selected_lambda = max([abs(float(v)) for v in lineage_lambdas.values()], default=0.0)

        candidate_table_keys = [
            "lineage_lambda_tables",
            "lineage_selection_table",
            "lineage_lambda_table",
        ]

    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Try to parse validation table if it exists.
    for key in candidate_table_keys:
        if key not in result:
            continue

        table = result[key]

        # lineage_lambda_tables may be dict lineage -> list of rows
        if isinstance(table, dict):
            rows = []
            for _, val in table.items():
                if isinstance(val, list):
                    rows.extend(val)
                elif isinstance(val, dict):
                    rows.append(val)
            table = rows

        if not isinstance(table, list) or not table:
            continue

        df = pd.DataFrame(table)

        # Try to infer column names.
        metric_cols = [c for c in df.columns if c == select_metric or c.endswith(select_metric)]
        lambda_cols = [c for c in df.columns if "lambda" in c.lower() or c.lower() in {"lam", "alpha"}]

        if metric_cols:
            metric_col = metric_cols[0]
            variant_best_val = float(df[metric_col].max())

            # If lambda=0 row exists, that is Ridge/no correction validation score.
            if lambda_cols:
                lcol = lambda_cols[0]
                zero = df[np.isclose(df[lcol].astype(float), 0.0)]
                if len(zero):
                    ridge_val = float(zero[metric_col].iloc[0])

            break

    if ridge_val is not None and variant_best_val is not None:
        return (variant_best_val - ridge_val) >= min_gain

    # Fallback: selected nonzero lambda means validation preferred some correction.
    # This is weaker than explicit gain threshold but still validation-only.
    try:
        return float(selected_lambda) > 1e-12
    except Exception:
        return False


def build_safe_rows(seed, result, variant, allowed):
    tm = result.get("test_metrics", {})

    ridge = tm.get("ridge", {})
    if variant == "global":
        cmopg_model = "ridge_cmopg_global"
        safe_model = "ridge_cmopg_safe_global"
    elif variant == "lineage":
        cmopg_model = "ridge_cmopg_lineage"
        safe_model = "ridge_cmopg_safe_lineage"
    else:
        raise ValueError(variant)

    cmopg = tm.get(cmopg_model, {})

    rows = []

    for model_name, metrics in [
        ("ridge", ridge),
        (cmopg_model, cmopg),
    ]:
        for metric, raw in metrics.items():
            rows.append({
                "seed": seed,
                "model": model_name,
                "metric": metric,
                "raw_value": raw,
                "value": -raw if metric == "rmse" else raw,
                "safe_allowed": None,
            })

    # Safe model equals C-MOPG if allowed, otherwise Ridge.
    chosen = cmopg if allowed else ridge
    for metric, raw in chosen.items():
        rows.append({
            "seed": seed,
            "model": safe_model,
            "metric": metric,
            "raw_value": raw,
            "value": -raw if metric == "rmse" else raw,
            "safe_allowed": allowed,
        })

    return rows


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    decisions = []
    missing = []

    for seed in seeds:
        p = find_json(seed, args.mode)

        if p is None:
            missing.append(seed)
            continue

        result = json.loads(p.read_text())

        global_allowed = extract_validation_decision(
            result,
            variant="global",
            select_metric=args.select_metric,
            min_gain=args.min_gain,
        )

        lineage_allowed = extract_validation_decision(
            result,
            variant="lineage",
            select_metric=args.select_metric,
            min_gain=args.min_gain,
        )

        decisions.append({
            "seed": seed,
            "source_file": str(p),
            "safe_global_allowed": global_allowed,
            "safe_lineage_allowed": lineage_allowed,
            "global_lambda": result.get("global_lambda", None),
            "n_nonzero_lineage_lambdas": sum(
                abs(float(v)) > 1e-12
                for v in (result.get("lineage_lambdas", {}) or {}).values()
            ),
        })

        rows.extend(build_safe_rows(seed, result, "global", global_allowed))
        rows.extend(build_safe_rows(seed, result, "lineage", lineage_allowed))

    df = pd.DataFrame(rows)
    ddf = pd.DataFrame(decisions)

    if df.empty:
        print("Missing seeds:", missing)
        raise SystemExit("No rows produced. Could not find result JSON files.")

    metric_path = outdir / f"{args.mode}_safe_variant_metric_rows.csv"
    decision_path = outdir / f"{args.mode}_safe_variant_decisions.csv"
    paired_path = outdir / f"{args.mode}_safe_variant_paired_tests.csv"

    df.to_csv(metric_path, index=False)
    ddf.to_csv(decision_path, index=False)

    print(f"\nSAFE VARIANT ANALYSIS — {args.mode}")
    print("-" * 140)
    print("Missing seeds:", missing)
    print("\nDecisions:")
    print(ddf.to_string(index=False))

    print("\nSUMMARY")
    print("-" * 140)
    model_order = [
        "ridge",
        "ridge_cmopg_global",
        "ridge_cmopg_safe_global",
        "ridge_cmopg_lineage",
        "ridge_cmopg_safe_lineage",
    ]

    for metric in METRICS:
        print(f"\n{metric}")
        for model in model_order:
            sub = df[(df["model"] == model) & (df["metric"] == metric)]
            if sub.empty:
                continue
            vals = sub["raw_value"].to_numpy()
            print(f"{model:<28} {vals.mean():.6f}±{vals.std(ddof=1):.6f}")

    tests = []

    for metric in METRICS:
        for target, control in [
            ("ridge_cmopg_global", "ridge"),
            ("ridge_cmopg_safe_global", "ridge"),
            ("ridge_cmopg_lineage", "ridge"),
            ("ridge_cmopg_safe_lineage", "ridge"),
            ("ridge_cmopg_safe_global", "ridge_cmopg_global"),
            ("ridge_cmopg_safe_lineage", "ridge_cmopg_lineage"),
            ("ridge_cmopg_safe_lineage", "ridge_cmopg_safe_global"),
            ("ridge_cmopg_safe_global", "ridge_cmopg_safe_lineage"),
        ]:
            r = paired_test(df, target, control, metric)
            if r:
                tests.append(r)

    tdf = pd.DataFrame(tests)
    tdf.to_csv(paired_path, index=False)

    print("\nSAFE TOP-K DIFFERENCES")
    print("-" * 140)

    for metric in ["precision@20", "jaccard@20", "ndcg@20", "precision@50", "ndcg@50"]:
        print(f"\n{metric}")
        for target, control in [
            ("ridge_cmopg_global", "ridge"),
            ("ridge_cmopg_safe_global", "ridge"),
            ("ridge_cmopg_lineage", "ridge"),
            ("ridge_cmopg_safe_lineage", "ridge"),
            ("ridge_cmopg_safe_global", "ridge_cmopg_global"),
            ("ridge_cmopg_safe_lineage", "ridge_cmopg_lineage"),
        ]:
            r = paired_test(df, target, control, metric)
            if r:
                print(
                    f"{target:<28} vs {control:<24} "
                    f"diff={r['mean_difference']:.6f} "
                    f"wins={r['wins']}/{r['n']} "
                    f"t_p={r['t_p']} "
                    f"wilcoxon_p={r['wilcoxon_p']} "
                    f"sign_p={r['sign_p']}"
                )

    print("\nSaved:")
    print(" -", metric_path)
    print(" -", decision_path)
    print(" -", paired_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["main", "external_24q4"])
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--select_metric", default="ndcg@20")
    parser.add_argument("--min_gain", type=float, default=0.0)
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()
    main(args)
