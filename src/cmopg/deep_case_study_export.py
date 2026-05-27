import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main(args):
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    events_path = outdir / "ridge_cmopg_rescued_events_k20.csv"
    if not events_path.exists():
        raise SystemExit(
            f"Missing {events_path}. Run effect_size_rescue_analysis.py first."
        )

    df = pd.read_csv(events_path)

    if df.empty:
        raise SystemExit("No rescued/lost events found.")

    rescued = df[df["event_type"] == "rescued_by_cmopg"].copy()

    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    if genes:
        focus = rescued[rescued["gene_name"].astype(str).isin(genes)].copy()
    else:
        focus = rescued.copy()

    group_cols = ["gene_name"]
    for c in ["lineage", "primary_disease"]:
        if c in focus.columns:
            group_cols.append(c)

    agg_dict = {
        "n_rescues": ("gene_name", "size"),
        "n_seeds": ("seed", "nunique"),
        "n_cells": ("cell_name", "nunique") if "cell_name" in focus.columns else ("cell_idx", "nunique"),
        "mean_true_rank": ("true_rank", "mean"),
        "mean_ridge_rank": ("ridge_rank", "mean"),
        "mean_cmopg_rank": ("cmopg_rank", "mean"),
        "mean_rank_gain_vs_ridge": ("rank_gain_vs_ridge", "mean"),
        "median_rank_gain_vs_ridge": ("rank_gain_vs_ridge", "median"),
        "mean_y_true": ("y_true", "mean"),
        "mean_ridge_pred": ("ridge_pred", "mean"),
    }

    pred_col = args.pred_col
    if pred_col in focus.columns:
        agg_dict["mean_cmopg_pred"] = (pred_col, "mean")

    if "gated_pareto_gate" in focus.columns:
        agg_dict["mean_gate"] = ("gated_pareto_gate", "mean")

    if "lineage_lambda_used" in focus.columns:
        agg_dict["mean_lambda_used"] = ("lineage_lambda_used", "mean")

    summary = (
        focus.groupby(group_cols, dropna=False)
        .agg(**agg_dict)
        .reset_index()
        .sort_values(["n_seeds", "n_rescues", "mean_rank_gain_vs_ridge"], ascending=[False, False, False])
    )

    # Add recommended interpretation labels.
    def label_gene(g):
        g = str(g)
        if g in {"MYC", "IRF4"}:
            return "positive_control_known_dependency"
        if g in {"RASGRP2"}:
            return "mechanistic_candidate"
        if g in {"TMT1A", "METTL7A"}:
            return "exploratory_hypothesis"
        return "additional_candidate"

    summary["case_type"] = summary["gene_name"].map(label_gene)

    out_summary = outdir / "deep_case_study_summary.csv"
    out_events = outdir / "deep_case_study_events.csv"

    summary.to_csv(out_summary, index=False)
    focus.to_csv(out_events, index=False)

    print("\nDEEP CASE-STUDY SUMMARY")
    print("-" * 160)
    print(summary.head(args.top_n).to_string(index=False))

    print("\nSuggested framing:")
    print("- MYC and IRF4: positive controls / sanity checks.")
    print("- RASGRP2: mechanistic candidate requiring pathway-level discussion.")
    print("- TMT1A/METTL7A: exploratory hypothesis; do not overclaim.")

    print("\nSaved:")
    print(" -", out_summary)
    print(" -", out_events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--genes", default="MYC,IRF4,RASGRP2,TMT1A,METTL7A")
    parser.add_argument("--pred_col", default="ridge_cmopg_lineage_pred")
    parser.add_argument("--top_n", type=int, default=50)
    args = parser.parse_args()
    main(args)
