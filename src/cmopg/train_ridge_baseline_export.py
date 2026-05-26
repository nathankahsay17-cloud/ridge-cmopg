import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .utils import load_config
from .train_residual_cmopg import load_all_batches
from .train_residual_ablation import set_seed, apply_missing_mode, MISSING_MAP


def clean_x(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e6, 1e6)
    return x


def clean_y(y):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    y = np.nan_to_num(y, nan=float(np.nanmedian(y)), posinf=float(np.nanmax(y)), neginf=float(np.nanmin(y)))
    return y


def metrics(y, p):
    y = clean_y(y)
    p = clean_y(p)

    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
        "spearman": float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
    }


def get_names_from_split(proc, split):
    test_csv = proc / f"splits_{split}" / "test.csv"

    if not test_csv.exists():
        return None

    df = pd.read_csv(test_csv)
    return df


def main(args):
    set_seed(args.seed)

    cfg = load_config(args.config)
    proc = Path(cfg["paths"]["processed_dir"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    metadata, train_batch, valid_batch, test_batch = load_all_batches(
        proc,
        cfg,
        args.split,
    )

    train_batch, valid_batch, test_batch = apply_missing_mode(
        train_batch,
        valid_batch,
        test_batch,
        args.missing_mode,
    )

    x_train = clean_x(train_batch[2].detach().cpu().numpy())
    y_train = clean_y(train_batch[3].detach().cpu().numpy())

    x_valid = clean_x(valid_batch[2].detach().cpu().numpy())
    y_valid = clean_y(valid_batch[3].detach().cpu().numpy())

    x_test = clean_x(test_batch[2].detach().cpu().numpy())
    y_test = clean_y(test_batch[3].detach().cpu().numpy())

    rng = np.random.default_rng(args.seed)

    if args.max_train and len(x_train) > args.max_train:
        idx = rng.choice(len(x_train), size=args.max_train, replace=False)
        x_train_fit = x_train[idx]
        y_train_fit = y_train[idx]
    else:
        x_train_fit = x_train
        y_train_fit = y_train

    alphas = [float(x) for x in args.alphas.split(",")]

    best = None
    rows = []

    print("=" * 100)
    print("STABLE RIDGE BASELINE")
    print("=" * 100)
    print(f"Seed: {args.seed}")
    print(f"Train fit examples: {len(x_train_fit):,}")
    print(f"Valid examples:     {len(x_valid):,}")
    print(f"Test examples:      {len(x_test):,}")
    print(f"Alphas:             {alphas}")
    print(f"Selection metric:   {args.select_metric}")

    for alpha in alphas:
        model = make_pipeline(
            VarianceThreshold(threshold=0.0),
            StandardScaler(),
            Ridge(alpha=alpha, solver="lsqr", max_iter=10000)
        )

        model.fit(x_train_fit, y_train_fit)

        pv = model.predict(x_valid)
        mv = metrics(y_valid, pv)

        if args.select_metric == "spearman":
            score = mv["spearman"]
        elif args.select_metric == "pearson":
            score = mv["pearson"]
        elif args.select_metric == "rmse":
            score = -mv["rmse"]
        else:
            raise ValueError(args.select_metric)

        rows.append({
            "alpha": alpha,
            "valid": mv,
            "score": score,
        })

        print(
            f"alpha={alpha:<10} "
            f"valid_rmse={mv['rmse']:.6f} "
            f"valid_pearson={mv['pearson']:.6f} "
            f"valid_spearman={mv['spearman']:.6f}"
        )

        if best is None or score > best["score"]:
            best = {
                "alpha": alpha,
                "score": score,
                "valid": mv,
                "model": model,
            }

    model = best["model"]
    pt = model.predict(x_test)
    mt = metrics(y_test, pt)

    print("\nBEST RIDGE")
    print("-" * 100)
    print("alpha:", best["alpha"])
    print("valid:", best["valid"])
    print("test:", mt)

    result = {
        "seed": args.seed,
        "split": args.split,
        "missing_mode": args.missing_mode,
        "select_metric": args.select_metric,
        "max_train": args.max_train,
        "best_alpha": best["alpha"],
        "valid": best["valid"],
        "test": mt,
        "alpha_table": rows,
    }

    out_json = outputs / f"ridge_baseline_seed{args.seed}_{args.split}_{args.missing_mode}_{args.select_metric}.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    # Export predictions with cell/gene names from split CSV if available.
    split_df = get_names_from_split(proc, args.split)

    pred_df = pd.DataFrame({
        "seed": args.seed,
        "cell_idx": test_batch[0].detach().cpu().numpy().reshape(-1),
        "gene_idx": test_batch[1].detach().cpu().numpy().reshape(-1),
        "y_true": y_test,
        "ridge_pred": pt,
    })

    if split_df is not None and len(split_df) == len(pred_df):
        pred_df["cell_name"] = split_df["DepMap_ID"].astype(str).values
        pred_df["gene_name"] = split_df["gene"].astype(str).values
    else:
        pred_df["cell_name"] = ""
        pred_df["gene_name"] = ""

    out_csv = outputs / f"ridge_predictions_{args.split}_seed{args.seed}_{args.missing_mode}_{args.select_metric}.csv"
    pred_df.to_csv(out_csv, index=False)

    print("\nSaved:")
    print(" -", out_json)
    print(" -", out_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--max_train", type=int, default=300000)
    parser.add_argument("--alphas", default="0.01,0.1,1,10,100,1000")
    parser.add_argument("--select_metric", default="spearman", choices=["spearman", "pearson", "rmse"])
    args = parser.parse_args()
    main(args)
