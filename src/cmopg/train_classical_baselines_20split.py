import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr

from .utils import load_config
from .train_residual_cmopg import load_all_batches
from .train_residual_ablation import set_seed, apply_missing_mode, MISSING_MAP


def metrics(y, p):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)

    p = np.nan_to_num(p, nan=float(np.nanmedian(y)), posinf=float(np.nanmax(y)), neginf=float(np.nanmin(y)))

    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "pearson": float(pearsonr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
        "spearman": float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else 0.0,
    }


def to_numpy_batch(batch):
    # pair features are batch[2], labels are batch[3]
    x = batch[2].detach().cpu().numpy()
    y = batch[3].detach().cpu().numpy()
    return x, y


def run_one(seed, args):
    set_seed(seed)

    cfg = load_config(f"config.seed{seed}.yaml")
    proc = Path(cfg["paths"]["processed_dir"])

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

    x_train, y_train = to_numpy_batch(train_batch)
    x_valid, y_valid = to_numpy_batch(valid_batch)
    x_test, y_test = to_numpy_batch(test_batch)

    # Optional subsample for expensive tree baselines.
    rng = np.random.default_rng(seed)
    if args.max_train and len(x_train) > args.max_train:
        idx = rng.choice(len(x_train), size=args.max_train, replace=False)
        x_train_fit = x_train[idx]
        y_train_fit = y_train[idx]
    else:
        x_train_fit = x_train
        y_train_fit = y_train

    out = {
        "seed": seed,
        "split": args.split,
        "missing_mode": args.missing_mode,
        "n_train_fit": int(len(x_train_fit)),
        "n_valid": int(len(x_valid)),
        "n_test": int(len(x_test)),
    }

    models = {
        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=args.ridge_alpha)
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=args.rf_estimators,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=args.hgb_iter,
            learning_rate=args.hgb_lr,
            max_leaf_nodes=args.hgb_max_leaf_nodes,
            l2_regularization=args.hgb_l2,
            random_state=seed,
        ),
    }

    for name, model in models.items():
        print(f"Training {name} seed={seed} on {len(x_train_fit):,} examples")

        model.fit(x_train_fit, y_train_fit)

        pv = model.predict(x_valid)
        pt = model.predict(x_test)

        out[f"{name}_valid"] = metrics(y_valid, pv)
        out[f"{name}_test"] = metrics(y_test, pt)

        print(name, "test", out[f"{name}_test"])

    return out


def main(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    Path("outputs").mkdir(exist_ok=True)

    rows = []

    for seed in seeds:
        result = run_one(seed, args)

        out_path = Path(f"outputs/classical_baselines_seed{seed}_{args.split}_{args.missing_mode}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        for key, val in result.items():
            if key.endswith("_test") and isinstance(val, dict):
                model = key.replace("_test", "")
                rows.append({
                    "seed": seed,
                    "model": model,
                    **val,
                })

    df = pd.DataFrame(rows)
    df.to_csv("outputs/classical_baselines_20split_results.csv", index=False)

    print("\nCLASSICAL BASELINES SUMMARY")
    print("-" * 100)
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        print(model)
        for metric in ["rmse", "mae", "pearson", "spearman"]:
            print(f"  {metric}: {sub[metric].mean():.6f}±{sub[metric].std(ddof=1):.6f}")

    print("\nSaved:")
    print(" - outputs/classical_baselines_20split_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--split", default="zero_shot_gene")
    parser.add_argument("--missing_mode", default="no_graph_stats", choices=list(MISSING_MAP.keys()))
    parser.add_argument("--max_train", type=int, default=300000)

    parser.add_argument("--ridge_alpha", type=float, default=10.0)

    parser.add_argument("--rf_estimators", type=int, default=200)
    parser.add_argument("--rf_max_depth", type=int, default=16)
    parser.add_argument("--rf_min_samples_leaf", type=int, default=20)

    parser.add_argument("--hgb_iter", type=int, default=300)
    parser.add_argument("--hgb_lr", type=float, default=0.05)
    parser.add_argument("--hgb_max_leaf_nodes", type=int, default=31)
    parser.add_argument("--hgb_l2", type=float, default=0.01)

    args = parser.parse_args()
    main(args)
